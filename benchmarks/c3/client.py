# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/c3/LICENSE).
"""Async OpenAI-compatible audio chat client, ASR fallback, and LLM judge client for C3."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
import soundfile
from pydantic import JsonValue

from benchmarks.c3.dataset import (
    C3InstanceRecord,
    read_json_file,
    resolve_safe_dataset_file,
    write_bytes_atomic,
)
from benchmarks.c3.prompts import (
    build_c3_judge_messages,
    extract_visible_assistant_text,
    parse_c3_judge_verdict,
)
from benchmarks.duplex_mpe.semantic import (
    DEFAULT_ASR_MODEL_ID,
    is_retryable_http_status,
)
from benchmarks.duplex_mpe.semantic import (
    validate_http_endpoint_url as _validate_strict_http_endpoint_url,
)

AudioContentWireFormat = Literal["audio_url", "input_audio"]
ModelRequestProfile = Literal["auto", "standard", "minicpm_o", "qwen3_omni"]
JudgeRequestProfile = Literal["auto", "standard", "qwen3"]
DEFAULT_HTTP_TIMEOUT_SECONDS = 300.0
MAX_HTTP_ATTEMPTS = 4


def validate_http_endpoint_url(raw_url: str, label: str = "endpoint_url") -> str:
    """Validate an HTTP(S) endpoint URL using the shared benchmark URL contract (no userinfo, query, or fragment)."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError(f"{label} must be a non-empty http(s) URL")
    stripped = raw_url.strip()
    is_valid = True
    try:
        _validate_strict_http_endpoint_url(stripped)
    except ValueError:
        is_valid = False
    if not is_valid:
        raise ValueError(
            f"Invalid {label}: must be an http(s) URL with a valid port (1..65535) "
            "and without embedded credentials, query string, or fragment"
        ) from None
    return stripped


def sanitize_endpoint_origin(raw_url: str) -> str:
    """Canonicalize an HTTP(S) base URL while preserving base path prefixes (e.g. `/v1`).

    Note: unlike `benchmarks.duplex_mpe.semantic.sanitize_endpoint_origin` (which strips the path
    down to `scheme://host[:port]`), C3 preserves normalized path prefixes such as `/v1` or reverse-proxy
    mounts in `run.json` and `judge_manifest.json` while still dropping userinfo, query, and fragment.
    """
    error_message: str | None = None
    scheme = ""
    hostname: str | None = None
    port: int | None = None
    clean_path = ""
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
            clean_path = parsed.path.rstrip("/")
    except ValueError:
        error_message = "Invalid endpoint URL: malformed authority or port"

    if error_message is not None or hostname is None:
        raise ValueError(error_message or "Invalid endpoint URL") from None

    host_display = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host_display}:{port}" if port is not None else host_display
    return urlunsplit((scheme, netloc, clean_path, "", ""))


def resolve_openai_api_url(base_url: str, endpoint_suffix: str) -> str:
    validated = validate_http_endpoint_url(base_url)
    canonical_origin = sanitize_endpoint_origin(validated)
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


def resolve_bearer_headers(api_key_env: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key_env is not None:
        env_name = api_key_env.strip()
        if not env_name:
            raise ValueError("api_key_env must be non-empty when provided")
        secret = os.environ.get(env_name)
        if not secret:
            raise ValueError(f"API key environment variable {env_name!r} is not set or empty")
        headers["Authorization"] = f"Bearer {secret}"
    else:
        headers["Authorization"] = "Bearer EMPTY"
    return headers


def resolve_effective_model_profile(
    requested_profile: ModelRequestProfile,
    served_model: str,
) -> Literal["standard", "minicpm_o", "qwen3_omni"]:
    if requested_profile != "auto":
        return requested_profile
    lowered = served_model.lower()
    if "minicpm" in lowered:
        return "minicpm_o"
    if "qwen3-omni" in lowered or "qwen3_omni" in lowered:
        return "qwen3_omni"
    return "standard"


def resolve_effective_judge_profile(
    requested_profile: JudgeRequestProfile,
    judge_model: str,
) -> Literal["standard", "qwen3"]:
    if requested_profile != "auto":
        return requested_profile
    return "qwen3" if "qwen3" in judge_model.lower() else "standard"


def encode_audio_file_part(
    audio_path: Path,
    *,
    wire_format: AudioContentWireFormat = "audio_url",
) -> tuple[dict[str, JsonValue], str]:
    raw_bytes = audio_path.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    ext = audio_path.suffix.lower().lstrip(".")
    mime_map = {
        "mp3": "audio/mpeg",
        "mpeg": "audio/mpeg",
        "wav": "audio/wav",
        "flac": "audio/flac",
        "ogg": "audio/ogg",
        "m4a": "audio/mp4",
    }
    mime_type = mime_map.get(ext, "audio/mpeg")
    fmt_name = "mp3" if ext in ("mp3", "mpeg", "") else ext
    if wire_format == "input_audio":
        part: dict[str, JsonValue] = {
            "type": "input_audio",
            "input_audio": {
                "data": b64_str,
                "format": fmt_name,
            },
        }
    else:
        part = {
            "type": "audio_url",
            "audio_url": {
                "url": f"data:{mime_type};base64,{b64_str}",
            },
        }
    return part, file_sha256


def compute_generation_config_sha256(
    *,
    model: str,
    discovered_model: str | None,
    requested_model_profile: str,
    effective_model_profile: str,
    effective_chat_template_kwargs: dict[str, JsonValue] | None,
    model_revision: str | None,
    launch_command: str | None,
    base_url: str,
    endpoint_sha256: str,
    audio_wire_format: str,
    system_prompt: str | None,
    system_prompt_sha256: str | None,
    modalities: list[JsonValue] | None,
    enable_thinking: bool | None,
    temperature: float,
    max_tokens: int,
    seed: int | None,
    retain_generated_audio: bool,
    allow_truncated_generations: bool,
    asr_base_url: str | None,
    asr_model: str | None,
) -> str:
    canonical: dict[str, JsonValue] = {
        "model": model,
        "discovered_model": discovered_model,
        "requested_model_profile": requested_model_profile,
        "effective_model_profile": effective_model_profile,
        "effective_chat_template_kwargs": effective_chat_template_kwargs,
        "model_revision": model_revision,
        "launch_command": launch_command,
        "base_url": base_url,
        "endpoint_sha256": endpoint_sha256,
        "audio_wire_format": audio_wire_format,
        "system_prompt": system_prompt,
        "system_prompt_sha256": system_prompt_sha256,
        "modalities": modalities,
        "enable_thinking": enable_thinking,
        "decoding": {
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "seed": seed,
        },
        "retain_generated_audio": retain_generated_audio,
        "allow_truncated_generations": allow_truncated_generations,
        "asr_base_url": asr_base_url,
        "asr_model": asr_model,
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_judge_config_sha256(
    *,
    name: str,
    model: str,
    model_revision: str | None,
    endpoint_sha256: str,
    effective_profile: str,
    enable_thinking: bool | None,
    chat_template_kwargs: dict[str, JsonValue] | None,
    temperature: float,
    max_tokens: int,
    seed: int | None,
) -> str:
    canonical: dict[str, JsonValue] = {
        "name": name,
        "model": model,
        "model_revision": model_revision,
        "endpoint_sha256": endpoint_sha256,
        "effective_profile": effective_profile,
        "enable_thinking": enable_thinking,
        "chat_template_kwargs": chat_template_kwargs,
        "decoding": {
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "seed": seed,
        },
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_decoded_audio_bytes(audio_bytes: bytes, label: str = "generated_audio") -> None:
    if not audio_bytes:
        raise ValueError(f"{label} decoded to empty bytes")
    try:
        header = soundfile.info(io.BytesIO(audio_bytes))
    except Exception as exc:
        raise ValueError(f"{label} is not a valid readable audio container: {exc}") from exc
    if header.frames <= 0 or header.samplerate <= 0 or header.channels < 1:
        raise ValueError(f"{label} has non-positive frames/samplerate/channels")


@dataclass(frozen=True, kw_only=True)
class C3JudgeEndpointConfig:
    name: str
    model: str
    model_revision: str | None = None
    base_url: str
    api_key_env: str | None = None
    request_profile: JudgeRequestProfile = "auto"
    max_concurrency: int = 8
    enable_thinking: bool | None = False
    temperature: float = 0.0
    max_tokens: int = 2048
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Judge name must be non-empty")
        if not self.model.strip():
            raise ValueError("Judge model must be non-empty")
        validate_http_endpoint_url(self.base_url, "judge.base_url")
        if self.max_concurrency < 1:
            raise ValueError("judge.max_concurrency must be >= 1")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError("judge.temperature must be finite and >= 0.0")
        if self.max_tokens < 16:
            raise ValueError("judge.max_tokens must be >= 16")

    @property
    def effective_profile(self) -> Literal["standard", "qwen3"]:
        return resolve_effective_judge_profile(self.request_profile, self.model)

    @property
    def effective_chat_template_kwargs(self) -> dict[str, JsonValue] | None:
        if self.effective_profile == "qwen3" and self.enable_thinking is not None:
            return {"enable_thinking": self.enable_thinking}
        return None

    @property
    def endpoint_sha256(self) -> str:
        return hashlib.sha256(resolve_openai_api_url(self.base_url, "/chat/completions").encode("utf-8")).hexdigest()

    @property
    def config_sha256(self) -> str:
        return compute_judge_config_sha256(
            name=self.name,
            model=self.model,
            model_revision=self.model_revision,
            endpoint_sha256=self.endpoint_sha256,
            effective_profile=self.effective_profile,
            enable_thinking=self.enable_thinking,
            chat_template_kwargs=self.effective_chat_template_kwargs,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
        )

    def to_public_metadata(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "model": self.model,
            "model_revision": self.model_revision,
            "base_url": sanitize_endpoint_origin(self.base_url),
            "endpoint_sha256": self.endpoint_sha256,
            "config_sha256": self.config_sha256,
            "effective_profile": self.effective_profile,
            "chat_template_kwargs": self.effective_chat_template_kwargs,
            "max_concurrency": self.max_concurrency,
            "enable_thinking": self.enable_thinking,
            "decoding": {
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "seed": self.seed,
            },
        }


def load_c3_judge_configs(config_path: Path) -> tuple[C3JudgeEndpointConfig, ...]:
    raw = read_json_file(config_path.expanduser().resolve())
    if isinstance(raw, dict) and "judges" in raw:
        raw_entries = raw["judges"]
        if not isinstance(raw_entries, list) or not raw_entries:
            raise ValueError(f"'judges' in {config_path} must be a non-empty JSON list")
        entries: list[JsonValue] = raw_entries
    elif isinstance(raw, dict):
        entries = [raw]
    elif isinstance(raw, list) and raw:
        entries = raw
    else:
        raise ValueError(f"Judge config {config_path} must be a JSON object or non-empty list of judge objects")

    parsed_configs: list[C3JudgeEndpointConfig] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"Judge config entry #{idx} in {config_path} must be a JSON object")
        model = item.get("model")
        base_url = item.get("base_url")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"Judge config entry #{idx} missing non-empty 'model'")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError(f"Judge config entry #{idx} missing non-empty 'base_url'")
        raw_name = item.get("name")
        judge_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else model.strip()
        if judge_name in seen_names:
            raise ValueError(f"Duplicate judge name {judge_name!r} in {config_path}; set distinct 'name' fields")
        seen_names.add(judge_name)

        raw_rev = item.get("model_revision")
        if raw_rev is not None and not isinstance(raw_rev, str):
            raise ValueError(f"Invalid model_revision in {config_path}")

        raw_key_env = item.get("api_key_env")
        if raw_key_env is not None and not isinstance(raw_key_env, str):
            raise ValueError(f"Invalid api_key_env in {config_path}")

        raw_prof = item.get("request_profile", "auto")
        if raw_prof not in ("auto", "standard", "qwen3"):
            raise ValueError(f"Unsupported judge request_profile={raw_prof!r} in {config_path}")
        judge_prof: JudgeRequestProfile = (
            "qwen3" if raw_prof == "qwen3" else ("standard" if raw_prof == "standard" else "auto")
        )

        raw_conc = item.get("max_concurrency", 8)
        if type(raw_conc) is not int or raw_conc < 1:
            raise ValueError(f"Invalid max_concurrency in {config_path}")

        raw_think = item.get("enable_thinking", False)
        if raw_think is not None and type(raw_think) is not bool:
            raise ValueError(f"Invalid enable_thinking in {config_path}; expected boolean or null")

        decoding = item.get("decoding") if isinstance(item.get("decoding"), dict) else {}
        assert isinstance(decoding, dict)
        raw_temp = decoding.get("temperature", item.get("temperature", 0.0))
        if not isinstance(raw_temp, int | float) or type(raw_temp) is bool:
            raise ValueError(f"Invalid temperature in {config_path}")
        raw_max_tok = decoding.get("max_tokens", item.get("max_tokens", 2048))
        if type(raw_max_tok) is not int or raw_max_tok < 16:
            raise ValueError(f"Invalid max_tokens in {config_path}")
        raw_seed = decoding.get("seed", item.get("seed"))
        if raw_seed is not None and type(raw_seed) is not int:
            raise ValueError(f"Invalid seed in {config_path}")

        parsed_configs.append(
            C3JudgeEndpointConfig(
                name=judge_name,
                model=model.strip(),
                model_revision=raw_rev,
                base_url=base_url.strip(),
                api_key_env=raw_key_env.strip() if isinstance(raw_key_env, str) and raw_key_env.strip() else None,
                request_profile=judge_prof,
                max_concurrency=raw_conc,
                enable_thinking=raw_think,
                temperature=float(raw_temp),
                max_tokens=raw_max_tok,
                seed=raw_seed,
            )
        )
    return tuple(parsed_configs)


async def post_json_with_retries(
    http_client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, JsonValue],
    max_attempts: int = MAX_HTTP_ATTEMPTS,
) -> dict[str, JsonValue]:
    """POST JSON with bounded exponential backoff over `is_retryable_http_status` (`408`/`429`/`5xx`).

    Uses `MAX_HTTP_ATTEMPTS = 4` (rather than `duplex_mpe`'s 3) to tolerate longer multimodal
    prefill queueing bursts on multi-turn audio-chat turns while sharing `is_retryable_http_status`.
    """
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = await http_client.post(url, headers=headers, json=payload)
            if is_retryable_http_status(resp.status_code) and attempt + 1 < max_attempts:
                await asyncio.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            resp.raise_for_status()
            body = resp.json()
            if not isinstance(body, dict):
                raise ValueError(
                    f"Expected JSON object from {sanitize_endpoint_origin(url)}, got {type(body).__name__}"
                )
            return body
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and not is_retryable_http_status(exc.response.status_code):
                body_preview = exc.response.text[:300]
                raise RuntimeError(
                    f"HTTP {exc.response.status_code} from {sanitize_endpoint_origin(url)}: {body_preview}"
                ) from exc
            if attempt + 1 < max_attempts:
                await asyncio.sleep(min(8.0, 0.75 * (2**attempt)))
    raise RuntimeError(
        f"Request to {sanitize_endpoint_origin(url)} failed after {max_attempts} attempts: {last_exc}"
    ) from last_exc


async def discover_served_model_id(
    http_client: httpx.AsyncClient,
    base_url: str,
    *,
    headers: dict[str, str],
) -> str | None:
    models_url = resolve_openai_api_url(base_url, "/models")
    try:
        resp = await http_client.get(models_url, headers=headers)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        if not isinstance(payload, dict):
            return None
        data = payload.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            model_id = data[0].get("id")
            if isinstance(model_id, str) and model_id.strip():
                return model_id.strip()
    except (httpx.HTTPError, ValueError):
        return None
    return None


async def transcribe_audio_bytes_via_http(
    http_client: httpx.AsyncClient,
    audio_bytes: bytes,
    *,
    filename: str,
    asr_base_url: str,
    asr_model: str,
    asr_api_key_env: str | None = None,
) -> str:
    url = resolve_openai_api_url(asr_base_url, "/audio/transcriptions")
    auth_headers = resolve_bearer_headers(asr_api_key_env)
    auth_headers.pop("Content-Type", None)
    last_exc: Exception | None = None
    for attempt in range(MAX_HTTP_ATTEMPTS):
        try:
            resp = await http_client.post(
                url,
                headers=auth_headers,
                data={"model": asr_model},
                files={"file": (filename, audio_bytes, "audio/wav")},
            )
            if is_retryable_http_status(resp.status_code) and attempt + 1 < MAX_HTTP_ATTEMPTS:
                await asyncio.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and isinstance(payload.get("text"), str):
                return payload["text"].strip()
            raise ValueError(f"Malformed ASR response from {sanitize_endpoint_origin(url)}")
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError) and not is_retryable_http_status(exc.response.status_code):
                body_preview = exc.response.text[:300]
                raise RuntimeError(
                    f"ASR HTTP {exc.response.status_code} from {sanitize_endpoint_origin(url)}: {body_preview}"
                ) from exc
            if attempt + 1 < MAX_HTTP_ATTEMPTS:
                await asyncio.sleep(min(8.0, 0.75 * (2**attempt)))
    raise RuntimeError(f"ASR transcription failed after {MAX_HTTP_ATTEMPTS} attempts: {last_exc}") from last_exc


def extract_text_and_audio_from_chat_response(
    response_body: dict[str, JsonValue],
) -> tuple[str | None, str | None, bytes | None, str | None, str | None]:
    """Extract `(assistant_text, reasoning_content, decoded_audio_bytes, audio_transcript, finish_reason)`."""
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Chat completion response contains no choices")
    choice0 = choices[0]
    finish_reason = str(choice0["finish_reason"]) if isinstance(choice0.get("finish_reason"), str) else None
    message = choice0.get("message")
    if not isinstance(message, dict):
        raise ValueError("Chat completion choice[0] contains no message object")

    raw_content = message.get("content")
    text_out: str | None = None
    if isinstance(raw_content, str):
        text_out = raw_content
    elif isinstance(raw_content, list):
        parts_txt: list[str] = []
        for part in raw_content:
            if isinstance(part, dict) and part.get("type") == "text":
                part_text = part.get("text")
                if isinstance(part_text, str):
                    parts_txt.append(part_text)
        if parts_txt:
            text_out = "".join(parts_txt)

    reasoning_out: str | None = None
    for r_key in ("reasoning_content", "reasoning"):
        r_val = message.get(r_key)
        if isinstance(r_val, str) and r_val.strip():
            reasoning_out = r_val
            break

    audio_bytes: bytes | None = None
    audio_transcript: str | None = None
    raw_audio = message.get("audio")
    if raw_audio is not None:
        if not isinstance(raw_audio, dict):
            raise ValueError("Chat completion message.audio must be a JSON object or null")
        if "data" in raw_audio and raw_audio["data"] is not None:
            b64_data = raw_audio.get("data")
            if not isinstance(b64_data, str) or not b64_data.strip():
                raise ValueError("Chat completion message.audio.data must be a non-empty base64 string")
            try:
                decoded = base64.b64decode(b64_data.strip(), validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"Invalid base64 in message.audio.data: {exc}") from exc
            validate_decoded_audio_bytes(decoded, label="message.audio.data")
            audio_bytes = decoded
        raw_tr = raw_audio.get("transcript")
        if isinstance(raw_tr, str) and raw_tr.strip():
            audio_transcript = raw_tr

    return text_out, reasoning_out, audio_bytes, audio_transcript, finish_reason


def build_model_chat_template_kwargs(
    effective_profile: Literal["standard", "minicpm_o", "qwen3_omni"],
    effective_modalities: list[JsonValue] | None,
    enable_thinking: bool | None = None,
) -> dict[str, JsonValue] | None:
    """Compute explicit `chat_template_kwargs` matching upstream model audio-input conventions.

    Note: Upstream `MiniCPM-o 4.5` (`modeling_minicpmo.py:chat()`) sets `use_tts_template=True`
    whenever any input message contains audio (`isinstance(c, np.ndarray) -> use_tts_template = True`),
    appending `<|tts_bos|>` to the assistant generation prompt even when `generate_audio=False`
    (`modalities=["text"]`). Without `use_tts_template=True` on audio inputs, the checkpoint can
    emit raw `<think>` text without `</think>` closure. When `effective_modalities` is `None`
    (`--modalities none`), `use_tts_template` is omitted unless `enable_thinking` is explicitly set.
    """
    out: dict[str, JsonValue] = {}
    if effective_profile == "minicpm_o" and effective_modalities is not None:
        out["use_tts_template"] = True
    if enable_thinking is not None and effective_profile in ("minicpm_o", "qwen3_omni"):
        out["enable_thinking"] = enable_thinking
    return out if out else None


async def run_c3_instance_generation(
    instance: C3InstanceRecord,
    *,
    dataset_root: Path,
    output_root: Path,
    http_client: httpx.AsyncClient,
    chat_completions_url: str,
    headers: dict[str, str],
    served_model: str,
    model_profile: ModelRequestProfile = "auto",
    wire_format: AudioContentWireFormat = "audio_url",
    system_prompt: str | None = None,
    modalities: tuple[str, ...] | None = ("text",),
    enable_thinking: bool | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int | None = None,
    retain_generated_audio: bool = True,
    persist_artifacts: bool = True,
    allow_truncated_generations: bool = False,
    generation_config_sha256: str | None = None,
    asr_base_url: str | None = None,
    asr_model: str = DEFAULT_ASR_MODEL_ID,
    asr_api_key_env: str | None = None,
) -> dict[str, JsonValue]:
    """Run single-turn or sequential multi-turn `/v1/chat/completions` inference for one C3 instance."""
    if instance.requires_manual_audio_judgment and not retain_generated_audio:
        raise ValueError(
            f"Manual speech-generation task {instance.key} requires retaining generated audio "
            "(remove --no-retain-audio)"
        )

    messages: list[JsonValue] = []
    if system_prompt is not None and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})

    effective_modalities: list[JsonValue] | None
    if instance.requires_manual_audio_judgment and modalities == ("text",):
        effective_modalities = ["text", "audio"]
    elif modalities is not None:
        effective_modalities = [str(m) for m in modalities]
    else:
        effective_modalities = None

    effective_profile = resolve_effective_model_profile(model_profile, served_model)
    template_kwargs = build_model_chat_template_kwargs(
        effective_profile,
        effective_modalities,
        enable_thinking=enable_thinking,
    )

    input_audio_sha256: list[JsonValue] = []
    raw_assistant_turns: list[JsonValue] = []
    reasoning_turns: list[JsonValue] = []
    assistant_turns: list[str] = []
    finish_reasons: list[JsonValue] = []
    truncated_turn_indices: list[JsonValue] = []
    retained_audio_relpaths: list[JsonValue] = []
    retained_audio_sha256: list[JsonValue] = []

    for turn_index, audio_rel in enumerate(instance.audio_relpaths):
        audio_file = await asyncio.to_thread(
            resolve_safe_dataset_file,
            dataset_root,
            audio_rel,
            must_exist=True,
        )
        audio_part, clip_sha = await asyncio.to_thread(
            encode_audio_file_part,
            audio_file,
            wire_format=wire_format,
        )
        input_audio_sha256.append(clip_sha)
        messages.append(
            {
                "role": "user",
                "content": [audio_part],
            }
        )

        payload: dict[str, JsonValue] = {
            "model": served_model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if effective_modalities is not None:
            payload["modalities"] = effective_modalities
        if seed is not None:
            payload["seed"] = seed
        if template_kwargs is not None:
            payload["chat_template_kwargs"] = template_kwargs

        resp_body = await post_json_with_retries(
            http_client,
            chat_completions_url,
            headers=headers,
            payload=payload,
        )
        text_out, reasoning_out, audio_bytes, audio_transcript, finish_reason = (
            extract_text_and_audio_from_chat_response(resp_body)
        )
        if finish_reason == "length":
            if not allow_truncated_generations:
                raise RuntimeError(
                    f"Model hit max_tokens={max_tokens} truncation (finish_reason='length') "
                    f"on {instance.key} turn {turn_index}"
                )
            truncated_turn_indices.append(turn_index)
        elif finish_reason not in (None, "stop", "eos"):
            raise RuntimeError(f"Unexpected finish_reason={finish_reason!r} on {instance.key} turn {turn_index}")
        finish_reasons.append(finish_reason)
        reasoning_turns.append(reasoning_out)

        if instance.requires_manual_audio_judgment and audio_bytes is None:
            raise RuntimeError(
                f"Manual phonological generation task {instance.key} requires spoken audio output, "
                "but the server response contained no message.audio bytes"
            )

        if audio_bytes is not None and retain_generated_audio and persist_artifacts:
            out_wav_rel = f"generated_audio/{instance.key}/turn_{turn_index}.wav"
            await asyncio.to_thread(write_bytes_atomic, output_root, out_wav_rel, audio_bytes)
            retained_audio_relpaths.append(out_wav_rel)
            retained_audio_sha256.append(hashlib.sha256(audio_bytes).hexdigest())

        raw_turn_text: str | None = None
        if text_out is not None and text_out.strip():
            raw_turn_text = text_out.strip()
        elif audio_transcript is not None and audio_transcript.strip():
            raw_turn_text = audio_transcript.strip()
        elif audio_bytes is not None and asr_base_url is not None:
            raw_turn_text = await transcribe_audio_bytes_via_http(
                http_client,
                audio_bytes,
                filename=f"{instance.key.replace('/', '_')}_{turn_index}.wav",
                asr_base_url=asr_base_url,
                asr_model=asr_model,
                asr_api_key_env=asr_api_key_env,
            )

        if raw_turn_text is None or not raw_turn_text.strip():
            raise RuntimeError(
                f"Model returned empty text for {instance.key} turn {turn_index} "
                "(and no audio transcript / --asr-base-url fallback produced text)"
            )

        raw_assistant_turns.append(raw_turn_text)
        visible_turn_text = extract_visible_assistant_text(raw_turn_text)
        if not visible_turn_text:
            raise RuntimeError(
                f"Model output for {instance.key} turn {turn_index} contained no visible answer outside <think> tags"
            )

        assistant_turns.append(visible_turn_text)
        messages.append({"role": "assistant", "content": visible_turn_text})

    assistant_turns_json: list[JsonValue] = [t for t in assistant_turns]
    audio_relpaths_json: list[JsonValue] = [p for p in instance.audio_relpaths]
    record: dict[str, JsonValue] = {
        "schema_version": 2,
        "key": instance.key,
        "language": instance.language,
        "category": instance.category,
        "data_id": instance.data_id,
        "phenomenon": instance.phenomenon,
        "instance_index": instance.instance_index,
        "is_multiturn": instance.is_multiturn,
        "requires_manual_audio_judgment": instance.requires_manual_audio_judgment,
        "effective_model_profile": effective_profile,
        "effective_modalities": effective_modalities,
        "effective_enable_thinking": enable_thinking,
        "effective_chat_template_kwargs": template_kwargs,
        "generation_config_sha256": generation_config_sha256,
        "audio_relpaths": audio_relpaths_json,
        "input_audio_sha256": input_audio_sha256,
        "raw_assistant_turns": raw_assistant_turns,
        "reasoning_turns": reasoning_turns,
        "assistant_turns": assistant_turns_json,
        "final_answer": assistant_turns[-1],
        "finish_reasons": finish_reasons,
        "truncated_turns": truncated_turn_indices,
    }
    if retained_audio_relpaths:
        record["retained_audio_relpaths"] = retained_audio_relpaths
        record["retained_audio_sha256"] = retained_audio_sha256
    return record


async def judge_single_c3_instance(
    instance: C3InstanceRecord,
    model_turn_responses: tuple[str, ...],
    *,
    prediction_sha256: str,
    judge_cfg: C3JudgeEndpointConfig,
    http_client: httpx.AsyncClient,
) -> dict[str, JsonValue]:
    messages, prompt_sha256 = build_c3_judge_messages(instance, model_turn_responses)
    judge_url = resolve_openai_api_url(judge_cfg.base_url, "/chat/completions")
    headers = resolve_bearer_headers(judge_cfg.api_key_env)

    msg_json: list[JsonValue] = [{"role": m["role"], "content": m["content"]} for m in messages]
    payload: dict[str, JsonValue] = {
        "model": judge_cfg.model,
        "messages": msg_json,
        "temperature": judge_cfg.temperature,
        "max_tokens": judge_cfg.max_tokens,
        "stream": False,
    }
    if judge_cfg.seed is not None:
        payload["seed"] = judge_cfg.seed
    tpl_kwargs = judge_cfg.effective_chat_template_kwargs
    if tpl_kwargs is not None:
        payload["chat_template_kwargs"] = tpl_kwargs

    resp_body = await post_json_with_retries(
        http_client,
        judge_url,
        headers=headers,
        payload=payload,
    )
    text_out, _, _, _, finish_reason = extract_text_and_audio_from_chat_response(resp_body)
    if finish_reason == "length":
        raise ValueError(f"Judge {judge_cfg.name!r} hit max_tokens truncation on {instance.key}")
    if finish_reason not in (None, "stop", "eos"):
        raise ValueError(
            f"Judge {judge_cfg.name!r} returned unexpected finish_reason={finish_reason!r} on {instance.key}"
        )
    if text_out is None or not text_out.strip():
        raise ValueError(f"Judge {judge_cfg.name!r} returned empty output on {instance.key}")

    is_correct = parse_c3_judge_verdict(text_out, instance.language)
    return {
        "schema_version": 2,
        "key": instance.key,
        "judge_name": judge_cfg.name,
        "judge_model": judge_cfg.model,
        "judge_model_revision": judge_cfg.model_revision,
        "judge_enable_thinking": judge_cfg.enable_thinking,
        "judge_effective_profile": judge_cfg.effective_profile,
        "judge_chat_template_kwargs": tpl_kwargs,
        "judge_decoding": {
            "temperature": judge_cfg.temperature,
            "max_tokens": judge_cfg.max_tokens,
            "seed": judge_cfg.seed,
        },
        "judge_endpoint_sha256": judge_cfg.endpoint_sha256,
        "judge_config_sha256": judge_cfg.config_sha256,
        "language": instance.language,
        "category": instance.category,
        "data_id": instance.data_id,
        "prompt_sha256": prompt_sha256,
        "prediction_sha256": prediction_sha256,
        "finish_reason": finish_reason if finish_reason is not None else "stop",
        "raw_verdict": text_out,
        "correct": is_correct,
    }
