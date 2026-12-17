# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see vllm_omni/benchmarks/c3/LICENSE).
"""``vllm bench serve --omni --dataset-name c3`` adapter and offline evaluation helpers."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import io
import json
import logging
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import pybase64 as base64
import soundfile
from pydantic import JsonValue

try:
    from vllm.benchmarks.datasets import SampleRequest
except ImportError:  # pragma: no cover - lightweight CPU / doc environments without vllm

    @dataclass
    class SampleRequest:  # type: ignore[no-redef]
        prompt: Any
        prompt_len: int
        expected_output_len: int
        multi_modal_data: Any = None
        lora_request: Any = None
        request_id: str | None = None
        request_overrides: dict[str, Any] | None = None
        chat_messages: list[dict[str, Any]] | None = None


try:
    from vllm_omni.metrics.definitions import compute_audio_rtf as _compute_audio_rtf
except ImportError:  # pragma: no cover - minimal offline environments without vllm / prometheus_client

    def _compute_audio_rtf(audio_generation_latency_s: float, audio_duration_s: float) -> float:
        return 0.0 if audio_duration_s <= 0 else audio_generation_latency_s / audio_duration_s


from vllm_omni.benchmarks.c3.dataset import (
    C3_DATASET_ID,
    C3_DATASET_REVISION,
    C3_MINI_PER_SUBTASK,
    C3_SUBTASK_SPECS,
    C3DatasetIdentity,
    C3InstanceRecord,
    EvaluationScope,
    LanguageCode,
    LanguageSelection,
    classify_c3_instance_key,
    load_c3_instances,
    resolve_c3_dataset_root,
    resolve_safe_dataset_file,
    validate_safe_task_key,
    verify_c3_dataset_against_inventory,
)
from vllm_omni.benchmarks.c3.io import (
    compute_file_sha256,
    read_json_file,
    resolve_safe_output_path,
    unlink_safe_output_path,
    write_bytes_atomic,
    write_json_safe,
    write_text_atomic,
)
from vllm_omni.benchmarks.c3.judge import (
    JUDGE_FAILURES_FILENAME,
    JUDGE_MANIFEST_FILENAME,
    JUDGMENTS_FILENAME,
    JUDGMENTS_JOURNAL_FILENAME,
    C3JudgeConfig,
    JudgeRequestProfile,
    load_c3_judge_configs,
    load_failure_ledger,
    load_validated_manual_annotations,
    load_validated_verdict_rows,
    parse_judge_failure_id,
    read_validated_judge_manifest,
    run_c3_judges_async,
)
from vllm_omni.benchmarks.c3.metrics import compute_language_c3_metrics, format_c3_markdown_table
from vllm_omni.benchmarks.c3.prompts import extract_visible_assistant_text
from vllm_omni.benchmarks.http_utils import (
    is_retryable_http_status,
    resolve_openai_api_url,
    unwrap_api_key,
    validate_http_endpoint_url,
)

logger = logging.getLogger(__name__)

DEFAULT_ASR_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
C3_DEFAULT_OUTPUT_LEN = 4096
PREDICTIONS_FILENAME = "predictions.json"
FAILURES_FILENAME = "failures.json"
RESULTS_JSON_FILENAME = "c3_results.json"
RESULTS_MD_FILENAME = "RESULTS.md"

ModelProfile = Literal["auto", "standard", "minicpm_o", "qwen3_omni"]
EffectiveModelProfile = Literal["standard", "minicpm_o", "qwen3_omni"]
AudioWireFormat = Literal["audio_url", "input_audio"]

_SCOPE_RANK: dict[EvaluationScope, int] = {
    "partial": 0,
    "single_turn": 1,
    "automatic": 2,
    "full": 3,
}

_CONTAINER_FORMAT_MAP: dict[str, tuple[str, str]] = {
    "WAV": (".wav", "audio/wav"),
    "WAVEX": (".wav", "audio/wav"),
    "FLAC": (".flac", "audio/flac"),
    "OGG": (".ogg", "audio/ogg"),
    "MP3": (".mp3", "audio/mpeg"),
}


@dataclass(frozen=True, kw_only=True)
class DecodedAudioFormat:
    container_format: str
    extension: str
    mime_type: str


def validate_decoded_audio_bytes(audio_bytes: bytes) -> DecodedAudioFormat:
    """Verify non-empty audio bytes via ``soundfile.info`` and resolve canonical file extension and MIME type."""
    if not audio_bytes:
        raise ValueError("Generated audio payload is empty")
    try:
        info = soundfile.info(io.BytesIO(audio_bytes))
    except Exception as exc:
        raise ValueError(f"Invalid generated audio container: {exc}") from exc
    if info.frames <= 0 or info.samplerate <= 0 or info.channels < 1:
        raise ValueError(
            f"Generated audio has invalid header (frames={info.frames}, sr={info.samplerate}, ch={info.channels})"
        )
    fmt_upper = (info.format or "WAV").upper()
    ext, mime = _CONTAINER_FORMAT_MAP.get(fmt_upper, (f".{fmt_upper.lower()}", "application/octet-stream"))
    return DecodedAudioFormat(container_format=fmt_upper, extension=ext, mime_type=mime)


def resolve_effective_model_profile(
    requested_profile: ModelProfile,
    model_id: str | None,
) -> EffectiveModelProfile:
    if requested_profile != "auto":
        return requested_profile
    lower = (model_id or "").lower()
    if "minicpm-o" in lower or "minicpm_o" in lower or "minicpmo" in lower:
        return "minicpm_o"
    if "qwen3-omni" in lower or "qwen3_omni" in lower or "qwen2.5-omni" in lower or "qwen2_5_omni" in lower:
        return "qwen3_omni"
    return "standard"


def _resolve_served_model_profile(
    requested_profile: ModelProfile,
    *model_candidates: str | None,
) -> EffectiveModelProfile:
    if requested_profile != "auto":
        return requested_profile
    for candidate in model_candidates:
        resolved = resolve_effective_model_profile("auto", candidate)
        if resolved != "standard":
            return resolved
    return "standard"


def build_model_chat_template_kwargs(
    effective_profile: EffectiveModelProfile,
    modalities: Sequence[str] | None,
    *,
    enable_thinking: bool | None = None,
) -> dict[str, JsonValue] | None:
    if effective_profile == "standard":
        if enable_thinking is not None:
            raise ValueError(
                "Explicit enable_thinking is not supported when model_profile resolves to 'standard' "
                "(pass --c3-model-profile qwen3_omni or minicpm_o, or leave --c3-enable-thinking auto)"
            )
        return None
    out: dict[str, JsonValue] = {}
    if effective_profile == "minicpm_o" and modalities is not None:
        out["use_tts_template"] = True
    if enable_thinking is not None:
        out["enable_thinking"] = enable_thinking
    return out or None


def encode_c3_input_audio_part(
    audio_path: Path,
    *,
    wire_format: AudioWireFormat = "audio_url",
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Read and base64-encode a C3 input MP3 clip into an OpenAI chat multimodal content part."""
    raw_bytes = audio_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Input audio SHA-256 changed on disk for {audio_path}: expected {expected_sha256}, got {actual_sha}"
        )
    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    if wire_format == "input_audio":
        return {"type": "input_audio", "input_audio": {"data": b64_str, "format": "mp3"}}, actual_sha
    return {"type": "audio_url", "audio_url": {"url": f"data:audio/mpeg;base64,{b64_str}"}}, actual_sha


async def transcribe_audio_bytes_via_asr(
    audio_bytes: bytes,
    audio_format: DecodedAudioFormat,
    *,
    asr_base_url: str,
    asr_model: str = DEFAULT_ASR_MODEL_ID,
    asr_api_key: str = "EMPTY",
    timeout_s: float = 120.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Transcribe an audio-only model reply via an OpenAI-compatible ``/v1/audio/transcriptions`` endpoint."""
    url = resolve_openai_api_url(asr_base_url, "/audio/transcriptions")
    token = unwrap_api_key(asr_api_key)
    headers = {"Authorization": f"Bearer {token or 'EMPTY'}"}
    filename = f"reply{audio_format.extension}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), transport=transport) as client:
        for attempt in range(3):
            resp = await client.post(
                url,
                headers=headers,
                data={"model": asr_model},
                files={"file": (filename, audio_bytes, audio_format.mime_type)},
            )
            if resp.status_code == 200:
                text = str(resp.json().get("text") or "").strip()
                if not text:
                    raise RuntimeError(f"ASR endpoint {url} returned empty transcript")
                return text
            if is_retryable_http_status(resp.status_code) and attempt < 2:
                await asyncio.sleep(0.2 * (2**attempt))
                continue
            raise RuntimeError(f"ASR HTTP {resp.status_code} from {url}: {resp.text[:300]}")
    raise RuntimeError(f"ASR transcription exhausted retries against {url}")


@dataclass(frozen=True, kw_only=True)
class C3EvaluationOptions:
    evaluate: bool = False
    judge_configs: tuple[C3JudgeConfig, ...] = ()
    judge_timeout_s: float = 180.0
    manual_annotations_path: Path | None = None


@dataclass(frozen=True, kw_only=True)
class C3RunContext:
    dataset_root: Path
    dataset_identity: C3DatasetIdentity
    language: LanguageSelection
    requested_scope: EvaluationScope
    effective_scope: EvaluationScope
    selected_instances: tuple[C3InstanceRecord, ...]
    output_dir: Path | None
    retain_audio: bool
    allow_truncated: bool
    model_profile: ModelProfile
    effective_model_profile: EffectiveModelProfile
    configured_model: str | None
    enable_thinking: bool | None
    modalities: tuple[str, ...] | None
    audio_wire_format: AudioWireFormat
    system_prompt: str | None
    asr_base_url: str | None
    asr_model: str
    asr_api_key: str = field(repr=False)
    evaluation: C3EvaluationOptions


@dataclass
class C3SampleRequest(SampleRequest):
    instance: C3InstanceRecord | None = None
    context: C3RunContext | None = field(default=None, repr=False)


@dataclass
class C3RetainedAudioBlob:
    turn_index: int
    relpath: str
    sha256: str
    raw_bytes: bytes = field(repr=False)


def build_judge_configs_from_args(args: argparse.Namespace) -> tuple[C3JudgeConfig, ...]:
    """Construct C3 judge configurations from ``--c3-judge-config`` or ``--c3-judge-model`` CLI flags."""
    judge_cfg_path = getattr(args, "c3_judge_config", None)
    if judge_cfg_path is not None:
        return load_c3_judge_configs(Path(judge_cfg_path))
    judge_model = getattr(args, "c3_judge_model", None)
    if not judge_model:
        return ()
    think_flag = getattr(args, "c3_judge_enable_thinking", "auto")
    enable_thinking: bool | None = None if think_flag == "auto" else (think_flag == "true")
    raw_prof = getattr(args, "c3_judge_profile", "auto")
    req_prof: JudgeRequestProfile = (
        "qwen3" if raw_prof == "qwen3" else ("standard" if raw_prof == "standard" else "auto")
    )
    return (
        C3JudgeConfig(
            name=str(getattr(args, "c3_judge_name", None) or "c3_judge"),
            model=str(judge_model),
            base_url=str(getattr(args, "c3_judge_base_url", "http://127.0.0.1:30000/v1")),
            api_key=unwrap_api_key(getattr(args, "c3_judge_api_key", "EMPTY")),
            request_profile=req_prof,
            enable_thinking=enable_thinking,
            temperature=0.0,
            max_tokens=int(getattr(args, "c3_judge_max_tokens", 2048)),
            seed=1,
            max_concurrency=int(getattr(args, "c3_eval_workers", 8)),
        ),
    )


def parse_c3_modalities_arg(raw_modalities: str | None) -> tuple[str, ...] | None:
    if raw_modalities is None:
        return ("text",)
    cleaned = raw_modalities.strip()
    if not cleaned:
        raise ValueError("--c3-modalities must be 'none' or a non-empty comma-separated list (e.g. 'text,audio')")
    if cleaned.lower() == "none":
        return None
    items = tuple(part.strip().lower() for part in cleaned.split(",") if part.strip())
    if not items or any(m not in ("text", "audio") for m in items):
        raise ValueError(f"Unsupported --c3-modalities={raw_modalities!r}; allowed values are 'text', 'audio', 'none'")
    return items


def _extract_extra_body_modalities(raw_extra_body: Any) -> tuple[bool, tuple[str, ...] | None]:
    """Inspect ``extra_body`` for an explicit ``modalities`` override and return ``(present, modalities)``."""
    if raw_extra_body is None:
        return False, None
    parsed: Any = raw_extra_body
    if isinstance(raw_extra_body, str):
        stripped = raw_extra_body.strip()
        if not stripped:
            return False, None
        parsed = json.loads(stripped)
    if not isinstance(parsed, dict) or "modalities" not in parsed:
        return False, None
    mod_val = parsed["modalities"]
    if mod_val is None:
        return True, None
    if (
        not isinstance(mod_val, list | tuple)
        or not mod_val
        or any(not isinstance(m, str) or m.strip().lower() not in ("text", "audio") for m in mod_val)
    ):
        raise ValueError(
            f"Unsupported extra_body modalities={mod_val!r}; expected a non-empty list of 'text'/'audio' or null"
        )
    return True, tuple(m.strip().lower() for m in mod_val)


def parse_c3_categories_arg(raw_categories: list[str] | tuple[str, ...] | None) -> tuple[str, ...] | None:
    if raw_categories is None:
        return None
    out: list[str] = []
    for raw in raw_categories:
        for piece in str(raw).split(","):
            stripped = piece.strip()
            if stripped:
                out.append(stripped if stripped.startswith("/") else f"/{stripped}")
    if not out:
        raise ValueError("--c3-categories must include at least one non-empty category path")
    return tuple(out)


def get_c3_samples(args: argparse.Namespace) -> list[SampleRequest]:
    """Load and verify C3 spoken-dialogue samples for ``vllm bench serve --omni --dataset-name c3``."""
    language: LanguageSelection = getattr(args, "c3_language", "all")
    requested_scope: EvaluationScope = getattr(args, "c3_scope", "automatic")
    mini = bool(getattr(args, "c3_mini", False))
    max_per_subtask: int | None = getattr(args, "c3_max_instances_per_subtask", None)
    categories_filter = parse_c3_categories_arg(getattr(args, "c3_categories", None))
    strict_checksums = not bool(getattr(args, "c3_no_strict_checksums", False))

    if requested_scope == "partial" and not (
        mini or categories_filter is not None or max_per_subtask is not None or bool(getattr(args, "num_prompts", 0))
    ):
        raise ValueError(
            "--c3-scope partial requires at least one subset selector "
            "(--c3-mini, --c3-categories, --c3-max-instances-per-subtask, or positive --num-prompts)"
        )

    is_subset = mini or categories_filter is not None or max_per_subtask is not None
    effective_scope: EvaluationScope = "partial" if is_subset else requested_scope

    dataset_root = resolve_c3_dataset_root(
        getattr(args, "dataset_path", None),
        language=language,
        strict_checksums=strict_checksums,
    )
    instances = load_c3_instances(
        dataset_root,
        language=language,
        scope=requested_scope,
        mini=mini,
        max_instances_per_subtask=max_per_subtask,
        categories_filter=categories_filter,
        enforce_expected_counts=(effective_scope != "partial"),
    )

    if not getattr(args, "disable_shuffle", True):
        instances = list(instances)
        random.Random(getattr(args, "seed", 0)).shuffle(instances)

    num_prompts = int(getattr(args, "num_prompts", 0) or 0)
    if num_prompts > 0 and num_prompts < len(instances):
        instances = instances[:num_prompts]
        effective_scope = "partial"
    if not instances:
        raise ValueError("No C3 instances were selected")

    audio_sha_cache: dict[str, str] = {}
    identity = verify_c3_dataset_against_inventory(
        dataset_root,
        instances=instances,
        verify_audio_headers=True,
        audio_sha_cache=audio_sha_cache,
    )
    if strict_checksums and not identity.matches_pinned_revision:
        raise ValueError(
            f"C3 dataset at {dataset_root} failed pinned SHA256SUMS verification "
            "(pass --c3-no-strict-checksums only for synthetic/custom local fixtures)"
        )

    retain_audio = not bool(getattr(args, "c3_no_retain_audio", False))
    has_manual = any(inst.requires_manual_audio_judgment for inst in instances)
    has_auto = any(not inst.requires_manual_audio_judgment for inst in instances)
    if has_manual and not retain_audio:
        raise ValueError(
            "--c3-no-retain-audio is incompatible with the selected instances: "
            "the selection includes manual speech-generation subtasks"
        )

    modalities = parse_c3_modalities_arg(getattr(args, "c3_modalities", None))
    has_extra_mod, extra_mod = _extract_extra_body_modalities(getattr(args, "extra_body", None))
    if has_manual and has_extra_mod and (extra_mod is None or "audio" not in extra_mod):
        raise ValueError(
            "--extra-body modalities must include 'audio' when the selected C3 instances "
            "include manual speech-generation subtasks"
        )

    model_profile: ModelProfile = getattr(args, "c3_model_profile", "auto")
    served_model_name = getattr(args, "served_model_name", None)
    configured_model = getattr(args, "model", None)
    has_known_model = bool(str(served_model_name or configured_model or "").strip())
    effective_profile = _resolve_served_model_profile(model_profile, served_model_name, configured_model)
    think_raw = getattr(args, "c3_enable_thinking", "auto")
    enable_thinking: bool | None = None if think_raw == "auto" else (think_raw == "true")
    # Validate profile + enable_thinking compatibility up front whenever the model or profile is already known
    # (when --model is omitted under --c3-model-profile auto, resolution defers until /v1/models discovery):
    if model_profile != "auto" or has_known_model:
        check_mod = extra_mod if has_extra_mod else modalities
        _ = build_model_chat_template_kwargs(effective_profile, check_mod, enable_thinking=enable_thinking)
        if has_manual:
            _ = build_model_chat_template_kwargs(effective_profile, ("text", "audio"), enable_thinking=enable_thinking)

    asr_base_url: str | None = getattr(args, "c3_asr_base_url", None)
    if asr_base_url is not None:
        validate_http_endpoint_url(asr_base_url, label="c3_asr_base_url")

    evaluate_flag = bool(getattr(args, "c3_evaluate", False))
    judge_configs = build_judge_configs_from_args(args) if evaluate_flag else ()
    manual_ann_raw = getattr(args, "c3_manual_annotations", None)
    manual_ann_path: Path | None = None
    if manual_ann_raw:
        manual_candidate = Path(manual_ann_raw).expanduser()
        if manual_candidate.is_symlink():
            raise ValueError(f"--c3-manual-annotations must not be a symlink: {manual_candidate}")
        manual_ann_path = manual_candidate
    if evaluate_flag and has_auto and not judge_configs:
        raise ValueError(
            "C3 evaluation (--c3-evaluate) with automatic subtasks requires --c3-judge-model (or --c3-judge-config)"
        )

    raw_out_dir = getattr(args, "c3_output_dir", None)
    output_dir: Path | None = None
    if raw_out_dir is not None:
        output_dir = Path(raw_out_dir).expanduser()
        if output_dir.is_symlink():
            raise ValueError(f"--c3-output-dir must not be a symlink: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_dir = output_dir.resolve()

    out_len = getattr(args, "output_len", None) or getattr(args, "c3_max_tokens", None) or C3_DEFAULT_OUTPUT_LEN
    if int(out_len) < 1:
        raise ValueError("C3 output_len / --c3-max-tokens must be >= 1")

    run_ctx = C3RunContext(
        dataset_root=dataset_root,
        dataset_identity=identity,
        language=language,
        requested_scope=requested_scope,
        effective_scope=effective_scope,
        selected_instances=tuple(instances),
        output_dir=output_dir,
        retain_audio=retain_audio,
        allow_truncated=bool(getattr(args, "c3_allow_truncated", False)),
        model_profile=model_profile,
        effective_model_profile=effective_profile,
        configured_model=str(served_model_name or configured_model) if has_known_model else None,
        enable_thinking=enable_thinking,
        modalities=modalities,
        audio_wire_format=getattr(args, "c3_audio_wire_format", "audio_url"),
        system_prompt=getattr(args, "c3_system_prompt", None),
        asr_base_url=asr_base_url,
        asr_model=str(getattr(args, "c3_asr_model", None) or DEFAULT_ASR_MODEL_ID),
        asr_api_key=unwrap_api_key(getattr(args, "c3_asr_api_key", "EMPTY")),
        evaluation=C3EvaluationOptions(
            evaluate=evaluate_flag or (manual_ann_path is not None),
            judge_configs=judge_configs,
            judge_timeout_s=float(getattr(args, "c3_judge_timeout_s", 180.0)),
            manual_annotations_path=manual_ann_path,
        ),
    )

    requests: list[SampleRequest] = [
        C3SampleRequest(
            prompt="",
            prompt_len=0,
            expected_output_len=int(out_len),
            request_id=f"{getattr(args, 'request_id_prefix', '') or ''}{idx}",
            instance=inst,
            context=run_ctx,
        )
        for idx, inst in enumerate(instances)
    ]
    args.num_prompts = len(requests)
    return requests


def attach_c3_sample(sample: SampleRequest, request_func_input: Any) -> None:
    """Bind ``C3SampleRequest`` onto ``RequestFuncInput`` for C3 dialogue dispatch."""
    if isinstance(sample, C3SampleRequest):
        setattr(request_func_input, "c3_sample", sample)


def bind_c3_request_func(
    input_requests: Sequence[Any],
    single_turn_request_func: Callable[..., Awaitable[Any]],
    *,
    output_factory: Callable[[], Any],
) -> Callable[..., Awaitable[Any]]:
    """Wrap ``single_turn_request_func`` with C3 multi-turn dialogue orchestration at the sample boundary."""
    if not any(isinstance(req, C3SampleRequest) for req in input_requests):
        return single_turn_request_func

    async def _c3_request_func(
        request_func_input: Any,
        session: Any,
        pbar: Any = None,
    ) -> Any:
        if getattr(request_func_input, "c3_sample", None) is None:
            return await single_turn_request_func(request_func_input=request_func_input, session=session, pbar=pbar)
        return await async_request_c3_chat_omni(
            request_func_input,
            session,
            pbar=pbar,
            single_turn_request_func=single_turn_request_func,
            output_factory=output_factory,
        )

    return _c3_request_func


async def async_request_c3_chat_omni(
    request_func_input: Any,
    session: Any,
    *,
    pbar: Any = None,
    single_turn_request_func: Callable[..., Awaitable[Any]],
    output_factory: Callable[[], Any],
) -> Any:
    """Execute a single-turn or sequential multi-turn C3 spoken dialogue through ``openai-chat-omni``."""
    sample: C3SampleRequest = getattr(request_func_input, "c3_sample")
    if sample.instance is None or sample.context is None:
        raise ValueError("C3SampleRequest is missing instance or context")
    inst = sample.instance
    ctx = sample.context

    # Pre-encode all input turn audio clips before issuing measured HTTP requests so local
    # disk reads do not inflate per-turn TTFT/E2EL measurements:
    encoded_turn_parts: list[dict[str, Any]] = []
    source_audio_shas: list[str] = []
    for audio_rel in inst.audio_relpaths:
        audio_file = resolve_safe_dataset_file(ctx.dataset_root, audio_rel, must_exist=True)
        expected_sha = ctx.dataset_identity.audio_sha256_by_relpath.get(audio_rel)
        part, actual_sha = await asyncio.to_thread(
            encode_c3_input_audio_part,
            audio_file,
            wire_format=ctx.audio_wire_format,
            expected_sha256=expected_sha,
        )
        encoded_turn_parts.append(part)
        source_audio_shas.append(actual_sha)

    per_turn_modalities: tuple[str, ...] | None = ctx.modalities
    if inst.requires_manual_audio_judgment and (per_turn_modalities is None or "audio" not in per_turn_modalities):
        per_turn_modalities = ("text", "audio")

    base_extra = dict(getattr(request_func_input, "extra_body", None) or {})
    has_extra_mod, extra_mod = _extract_extra_body_modalities(base_extra)
    if has_extra_mod:
        if inst.requires_manual_audio_judgment and (extra_mod is None or "audio" not in extra_mod):
            raise ValueError("extra_body modalities must include 'audio' for manual speech-generation C3 subtasks")
        effective_turn_modalities = extra_mod
        if extra_mod is None:
            base_extra.pop("modalities", None)
        else:
            base_extra["modalities"] = list(extra_mod)
    else:
        effective_turn_modalities = per_turn_modalities
        if effective_turn_modalities is not None:
            base_extra["modalities"] = list(effective_turn_modalities)

    effective_profile = _resolve_served_model_profile(
        ctx.model_profile,
        getattr(request_func_input, "model_name", None),
        getattr(request_func_input, "model", None),
        ctx.configured_model,
    )
    tpl_kwargs = build_model_chat_template_kwargs(
        effective_profile,
        effective_turn_modalities,
        enable_thinking=ctx.enable_thinking,
    )
    if tpl_kwargs is not None:
        existing_tpl = base_extra.get("chat_template_kwargs")
        merged_tpl = {**tpl_kwargs, **(existing_tpl if isinstance(existing_tpl, dict) else {})}
        base_extra["chat_template_kwargs"] = merged_tpl

    conversation: list[dict[str, Any]] = []
    if ctx.system_prompt:
        conversation.append({"role": "system", "content": ctx.system_prompt})

    need_audio_bytes = bool(
        (ctx.retain_audio and ctx.output_dir is not None)
        or inst.requires_manual_audio_judgment
        or (ctx.asr_base_url is not None)
    )

    turn_outputs: list[Any] = []
    visible_turn_responses: list[str] = []
    raw_turn_responses: list[str] = []
    truncated_turns: list[int] = []
    retained_blobs: list[C3RetainedAudioBlob] = []
    failure_error: str | None = None

    for turn_idx, audio_part in enumerate(encoded_turn_parts):
        conversation.append({"role": "user", "content": [audio_part]})
        turn_rfi = copy.copy(request_func_input)
        setattr(turn_rfi, "c3_sample", None)
        setattr(turn_rfi, "extra_body", dict(base_extra))
        setattr(turn_rfi, "capture_output_audio", need_audio_bytes)
        setattr(turn_rfi, "omni_chat_messages", [dict(m) for m in conversation])

        turn_out = await single_turn_request_func(turn_rfi, session, pbar=None)
        turn_outputs.append(turn_out)
        if not getattr(turn_out, "success", False):
            failure_error = str(getattr(turn_out, "error", "") or f"Turn {turn_idx} HTTP request failed")
            break

        finish_reason = getattr(turn_out, "finish_reason", None)
        if finish_reason == "length":
            truncated_turns.append(turn_idx)
            if not ctx.allow_truncated:
                failure_error = f"Turn {turn_idx} hit max_tokens truncation (finish_reason='length')"
                break

        raw_audio: bytes | None = getattr(turn_out, "output_audio_bytes", None)
        audio_fmt: DecodedAudioFormat | None = None
        if raw_audio:
            try:
                audio_fmt = validate_decoded_audio_bytes(raw_audio)
            except ValueError as exc:
                failure_error = f"Turn {turn_idx} returned invalid audio payload: {exc}"
                break
            if ctx.retain_audio:
                audio_sha = hashlib.sha256(raw_audio).hexdigest()
                rel_out = f"generated_audio/{inst.key}/turn_{turn_idx}{audio_fmt.extension}"
                retained_blobs.append(
                    C3RetainedAudioBlob(
                        turn_index=turn_idx,
                        relpath=rel_out,
                        sha256=audio_sha,
                        raw_bytes=raw_audio,
                    )
                )
        elif inst.requires_manual_audio_judgment:
            failure_error = f"Manual speech-generation task {inst.key} turn {turn_idx} returned no audio output"
            break

        raw_text = str(getattr(turn_out, "generated_text", "") or "")
        if not raw_text.strip() and raw_audio and audio_fmt is not None and ctx.asr_base_url is not None:
            try:
                raw_text = await transcribe_audio_bytes_via_asr(
                    raw_audio,
                    audio_fmt,
                    asr_base_url=ctx.asr_base_url,
                    asr_model=ctx.asr_model,
                    asr_api_key=ctx.asr_api_key,
                )
            except Exception as exc:  # noqa: BLE001
                failure_error = f"Turn {turn_idx} ASR fallback failed: {exc}"
                break

        try:
            visible_text = extract_visible_assistant_text(raw_text)
        except ValueError as exc:
            failure_error = f"Turn {turn_idx} malformed reasoning tags: {exc}"
            break

        if not visible_text and not inst.requires_manual_audio_judgment:
            failure_error = f"Turn {turn_idx} produced empty visible assistant text"
            break

        raw_turn_responses.append(raw_text)
        visible_turn_responses.append(visible_text)
        conversation.append({"role": "assistant", "content": visible_text})

    agg = output_factory()
    setattr(agg, "c3_effective_model_profile", effective_profile)
    if turn_outputs:
        first_out = turn_outputs[0]
        agg.start_time = getattr(first_out, "start_time", 0.0)
        agg.latency = sum(float(getattr(t, "latency", 0.0) or 0.0) for t in turn_outputs)
        agg.ttft = float(getattr(first_out, "ttft", 0.0) or 0.0)
        agg.itl = [float(val) for t in turn_outputs for val in (getattr(t, "itl", None) or [])]
        if agg.itl:
            agg.text_latency = agg.ttft + sum(agg.itl)
        else:
            agg.text_latency = float(getattr(first_out, "text_latency", 0.0) or 0.0)
        agg.prompt_len = sum(int(getattr(t, "prompt_len", 0) or 0) for t in turn_outputs)
        agg.output_tokens = sum(int(getattr(t, "output_tokens", 0) or 0) for t in turn_outputs)
        agg.audio_ttfp = next(
            (
                float(getattr(t, "audio_ttfp", 0.0))
                for t in turn_outputs
                if float(getattr(t, "audio_ttfp", 0.0) or 0.0) > 0
            ),
            0.0,
        )
        agg.audio_duration = sum(float(getattr(t, "audio_duration", 0.0) or 0.0) for t in turn_outputs)
        agg.audio_frames = sum(int(getattr(t, "audio_frames", 0) or 0) for t in turn_outputs)
        total_audio_lat = sum(
            float(getattr(t, "audio_latency")) for t in turn_outputs if getattr(t, "audio_latency", None) is not None
        )
        agg.audio_latency = total_audio_lat if agg.audio_duration > 0 else None
        if agg.audio_duration > 0 and total_audio_lat > 0:
            agg.audio_rtf = _compute_audio_rtf(total_audio_lat, agg.audio_duration)
        agg.stage_metrics = next(
            (getattr(t, "stage_metrics") for t in reversed(turn_outputs) if getattr(t, "stage_metrics", None)),
            {},
        )
        agg.timed_out = any(bool(getattr(t, "timed_out", False)) for t in turn_outputs)
        agg.finish_reason = getattr(turn_outputs[-1], "finish_reason", None)

    if failure_error is None and len(visible_turn_responses) == len(encoded_turn_parts):
        agg.success = True
        agg.error = ""
        agg.generated_text = "\n".join(visible_turn_responses)
        prediction_record: dict[str, JsonValue] = {
            "schema_version": 2,
            "key": inst.key,
            "language": inst.language,
            "category": inst.category,
            "phenomenon": inst.phenomenon,
            "turn_responses": [str(x) for x in visible_turn_responses],
            "raw_turn_responses": [str(x) for x in raw_turn_responses],
            "source_audio_sha256": [str(s) for s in source_audio_shas],
            "truncated_turns": [int(i) for i in truncated_turns],
            "retained_audio_relpaths": [b.relpath for b in retained_blobs],
            "retained_audio_sha256": [b.sha256 for b in retained_blobs],
        }
        setattr(agg, "c3_prediction_record", prediction_record)
        setattr(agg, "c3_retained_blobs", retained_blobs)
    else:
        agg.success = False
        agg.error = failure_error or "Incomplete C3 multi-turn generation"

    if pbar is not None:
        pbar.update(1)
    return agg


async def score_c3_predictions_async(
    *,
    instances: list[C3InstanceRecord],
    effective_scope: EvaluationScope,
    predictions_by_key: dict[str, dict[str, JsonValue]],
    failed_generations: dict[str, str],
    judge_configs: tuple[C3JudgeConfig, ...] = (),
    manual_annotations_path: Path | None = None,
    output_dir: Path | None = None,
    judge_timeout_s: float = 180.0,
    run_judges: bool = True,
    judge_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, JsonValue]:
    """Run optional C3 LLM judging + manual annotation scoring and build the C3 accuracy summary."""
    instances_by_key = {inst.key: inst for inst in instances}
    is_manual_only = bool(instances) and all(inst.requires_manual_audio_judgment for inst in instances)
    has_auto = any(not inst.requires_manual_audio_judgment for inst in instances)

    verdict_rows: list[dict[str, JsonValue]] = []
    failed_judgments: dict[str, str] = {}
    manifest_judge_names: tuple[str, ...] = ()

    if run_judges and judge_configs and has_auto:
        verdict_rows, failed_judgments = await run_c3_judges_async(
            instances,
            predictions_by_key,
            judge_configs,
            output_dir=output_dir,
            timeout_s=judge_timeout_s,
            transport=judge_transport,
        )
    elif output_dir is not None and has_auto:
        manifest_map, manifest_order = await asyncio.to_thread(read_validated_judge_manifest, output_dir)
        manifest_judge_names = tuple(manifest_order)
        manifest_shas = {name: str(meta["config_sha256"]) for name, meta in manifest_map.items()}
        all_rows = await asyncio.to_thread(
            load_validated_verdict_rows,
            output_dir,
            instances_by_key,
            predictions_by_key,
            expected_judges=judge_configs,
            manifest_shas=manifest_shas if manifest_shas else None,
        )
        verdict_rows = [r for r in all_rows if str(r["key"]) in instances_by_key]
        raw_j_fails = await asyncio.to_thread(
            load_failure_ledger,
            resolve_safe_output_path(output_dir, JUDGE_FAILURES_FILENAME),
        )
        if not judge_configs:
            global_judges = {str(r["judge_name"]) for r in all_rows}
            for fid in raw_j_fails:
                parsed = parse_judge_failure_id(fid)
                if parsed is not None:
                    global_judges.add(parsed[0])
            extra = sorted(global_judges - set(manifest_judge_names))
            manifest_judge_names = tuple(list(manifest_judge_names) + extra)

        active_check = {j.name for j in judge_configs} if judge_configs else set(manifest_judge_names)
        resolved_pairs = {(str(r["key"]), str(r["judge_name"])) for r in verdict_rows}
        for fid, reason in raw_j_fails.items():
            parsed = parse_judge_failure_id(fid)
            if parsed is not None and parsed[0] in active_check and parsed[1] in instances_by_key:
                if (parsed[1], parsed[0]) not in resolved_pairs:
                    failed_judgments[fid] = reason

    manual_verdicts: dict[str, bool] = {}
    manual_meta: dict[str, JsonValue] | None = None
    if manual_annotations_path is not None:
        manual_verdicts, manual_meta = await asyncio.to_thread(
            load_validated_manual_annotations,
            manual_annotations_path,
            instances_by_key,
            predictions_by_key,
            output_dir=output_dir,
        )

    if is_manual_only:
        judge_names: tuple[str, ...] = ("manual",) if manual_meta is not None else ("unjudged",)
    elif judge_configs:
        judge_names = tuple(j.name for j in judge_configs)
    elif manifest_judge_names:
        judge_names = manifest_judge_names
    else:
        judge_names = ("unjudged",)

    active_set = set(judge_names)
    verdicts_by_key: dict[str, dict[str, bool]] = {}
    for row in verdict_rows:
        k = str(row["key"])
        jn = str(row["judge_name"])
        if jn in active_set:
            verdicts_by_key.setdefault(k, {})[jn] = bool(row["correct"])
    for m_key, m_val in manual_verdicts.items():
        for jn in judge_names:
            verdicts_by_key.setdefault(m_key, {})[jn] = m_val

    all_languages: tuple[LanguageCode, ...] = ("english", "chinese")
    present_langs: list[LanguageCode] = [
        lang for lang in all_languages if any(inst.language == lang for inst in instances)
    ]
    incomplete_langs: set[str] = set()
    for inst in instances:
        if inst.key not in predictions_by_key or inst.key in failed_generations:
            incomplete_langs.add(inst.language)

    lang_summaries: dict[str, dict[str, JsonValue]] = {}
    total_pending_judgments = 0
    for lang in present_langs:
        l_summary = compute_language_c3_metrics(
            language=lang,
            selected_instances=instances,
            verdicts_by_key=verdicts_by_key,
            judge_names=judge_names,
            scope=effective_scope,
        )
        lang_summaries[lang] = l_summary
        micro_blk = l_summary.get("micro_accuracy")
        if isinstance(micro_blk, dict) and type(micro_blk.get("pending_judgments")) is int:
            total_pending_judgments += int(micro_blk["pending_judgments"])  # type: ignore[arg-type]

    is_complete = (
        len(predictions_by_key) == len(instances)
        and not failed_generations
        and not failed_judgments
        and total_pending_judgments == 0
        and judge_names != ("unjudged",)
    )

    bilingual_macro: float | None = None
    if "english" in lang_summaries and "chinese" in lang_summaries:
        en_mac = lang_summaries["english"]["macro_accuracy"]
        zh_mac = lang_summaries["chinese"]["macro_accuracy"]
        if isinstance(en_mac, dict) and isinstance(zh_mac, dict):
            ev, zv = en_mac.get("mean_accuracy"), zh_mac.get("mean_accuracy")
            if (
                isinstance(ev, int | float)
                and not isinstance(ev, bool)
                and isinstance(zv, int | float)
                and not isinstance(zv, bool)
            ):
                bilingual_macro = round((float(ev) + float(zv)) / 2.0, 4)

    markdown_report = format_c3_markdown_table(
        lang_summaries,
        scope=effective_scope,
        judge_names=judge_names,
        is_complete=is_complete,
        incomplete_languages=frozenset(incomplete_langs),
        selected_count=len(instances),
        generated_count=len(predictions_by_key),
        failed_generation_count=len(failed_generations),
        pending_judge_count=total_pending_judgments,
        failed_judge_count=len(failed_judgments),
    )

    languages_json: dict[str, JsonValue] = {k: v for k, v in lang_summaries.items()}
    summary: dict[str, JsonValue] = {
        "dataset_id": C3_DATASET_ID,
        "dataset_revision": C3_DATASET_REVISION,
        "status": "complete" if is_complete else "incomplete",
        "scope": effective_scope,
        "judges": [str(j) for j in judge_names],
        "selected_instances": len(instances),
        "generated_instances": len(predictions_by_key),
        "failed_generations": {k: v for k, v in failed_generations.items()},
        "pending_judgments": total_pending_judgments,
        "failed_judgments": {k: v for k, v in failed_judgments.items()},
        "manual_annotations": manual_meta,
        "bilingual_mean_macro_accuracy": bilingual_macro,
        "languages": languages_json,
        "markdown_table": markdown_report,
    }

    if output_dir is not None:
        await asyncio.to_thread(
            write_text_atomic,
            output_dir,
            RESULTS_MD_FILENAME,
            f"# C3 Benchmark Results\n\n{markdown_report}",
        )
        await asyncio.to_thread(write_json_safe, output_dir, RESULTS_JSON_FILENAME, summary)
    return summary


def extract_flat_c3_result_fields(c3_summary: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Project top-level flat C3 accuracy keys for ``vllm bench serve --save-result`` JSON."""
    flat: dict[str, JsonValue] = {
        "c3_status": c3_summary.get("status"),
        "c3_scope": c3_summary.get("scope"),
        "c3_bilingual_mean_macro_accuracy": c3_summary.get("bilingual_mean_macro_accuracy"),
    }
    langs = c3_summary.get("languages")
    if isinstance(langs, dict):
        for lang in ("english", "chinese"):
            l_obj = langs.get(lang)
            if isinstance(l_obj, dict):
                mac = l_obj.get("macro_accuracy")
                mic = l_obj.get("micro_accuracy")
                flat[f"c3_{lang}_macro_accuracy"] = mac.get("mean_accuracy") if isinstance(mac, dict) else None
                flat[f"c3_{lang}_micro_accuracy"] = mic.get("mean_accuracy") if isinstance(mic, dict) else None
    return flat


async def finalize_c3_eval(
    samples: list[Any],
    outputs: list[Any],
    *,
    judge_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, JsonValue] | None:
    """Persist C3 artifacts and run optional post-timing LLM judging after ``vllm bench serve`` completes."""
    rows = [
        (sample, output) for sample, output in zip(samples, outputs, strict=True) if isinstance(sample, C3SampleRequest)
    ]
    if not rows:
        return None
    ctx = rows[0][0].context
    if ctx is None:
        return None

    predictions_by_key: dict[str, dict[str, JsonValue]] = {}
    failed_generations: dict[str, str] = {}
    all_blobs: list[C3RetainedAudioBlob] = []

    for sample, output in rows:
        if sample.instance is None:
            raise ValueError("C3SampleRequest is missing instance")
        key = sample.instance.key
        pred = getattr(output, "c3_prediction_record", None)
        if getattr(output, "success", False) and isinstance(pred, dict):
            predictions_by_key[key] = pred
            blobs = getattr(output, "c3_retained_blobs", None)
            if isinstance(blobs, list):
                all_blobs.extend(blobs)
        else:
            failed_generations[key] = str(getattr(output, "error", "") or "Request failed")

    observed_profile: EffectiveModelProfile = next(
        (
            getattr(output, "c3_effective_model_profile")
            for _, output in rows
            if getattr(output, "c3_effective_model_profile", None) in ("standard", "minicpm_o", "qwen3_omni")
        ),
        ctx.effective_model_profile,
    )

    if ctx.output_dir is not None:
        for blob in all_blobs:
            await asyncio.to_thread(write_bytes_atomic, ctx.output_dir, blob.relpath, blob.raw_bytes)
        run_meta: dict[str, JsonValue] = {
            "schema_version": 2,
            "dataset_id": C3_DATASET_ID,
            "dataset_revision": C3_DATASET_REVISION,
            "dataset_matches_pinned": ctx.dataset_identity.matches_pinned_revision,
            "language": ctx.language,
            "requested_scope": ctx.requested_scope,
            "effective_scope": ctx.effective_scope,
            "selected_instance_keys": [inst.key for inst in ctx.selected_instances],
            "model_profile": ctx.model_profile,
            "effective_model_profile": observed_profile,
            "enable_thinking": ctx.enable_thinking,
            "modalities": list(ctx.modalities) if ctx.modalities is not None else None,
            "retain_audio": ctx.retain_audio,
            "allow_truncated": ctx.allow_truncated,
        }
        await asyncio.to_thread(write_json_safe, ctx.output_dir, "run.json", run_meta)
        preds_payload: dict[str, JsonValue] = {k: predictions_by_key[k] for k in sorted(predictions_by_key)}
        await asyncio.to_thread(write_json_safe, ctx.output_dir, PREDICTIONS_FILENAME, preds_payload)
        if failed_generations:
            fails_payload: dict[str, JsonValue] = dict(failed_generations)
            await asyncio.to_thread(write_json_safe, ctx.output_dir, FAILURES_FILENAME, fails_payload)
        else:
            await asyncio.to_thread(unlink_safe_output_path, ctx.output_dir, FAILURES_FILENAME)
        for stale_eval_file in (
            JUDGMENTS_FILENAME,
            JUDGMENTS_JOURNAL_FILENAME,
            JUDGE_MANIFEST_FILENAME,
            JUDGE_FAILURES_FILENAME,
            RESULTS_MD_FILENAME,
            RESULTS_JSON_FILENAME,
        ):
            await asyncio.to_thread(unlink_safe_output_path, ctx.output_dir, stale_eval_file)

    if not ctx.evaluation.evaluate:
        return {
            "dataset_id": C3_DATASET_ID,
            "dataset_revision": C3_DATASET_REVISION,
            "status": "generated" if not failed_generations else "incomplete",
            "scope": ctx.effective_scope,
            "output_dir": str(ctx.output_dir) if ctx.output_dir is not None else None,
            "selected_instances": len(ctx.selected_instances),
            "generated_instances": len(predictions_by_key),
            "failed_generations": {k: v for k, v in failed_generations.items()},
        }

    summary = await score_c3_predictions_async(
        instances=list(ctx.selected_instances),
        effective_scope=ctx.effective_scope,
        predictions_by_key=predictions_by_key,
        failed_generations=failed_generations,
        judge_configs=ctx.evaluation.judge_configs,
        manual_annotations_path=ctx.evaluation.manual_annotations_path,
        output_dir=ctx.output_dir,
        judge_timeout_s=ctx.evaluation.judge_timeout_s,
        run_judges=bool(ctx.evaluation.judge_configs),
        judge_transport=judge_transport,
    )
    if ctx.output_dir is not None:
        summary["output_dir"] = str(ctx.output_dir)
    return summary


def _narrow_saved_instance_keys(
    saved_keys: Sequence[str],
    *,
    language: LanguageSelection | None,
    scope: EvaluationScope | None,
    mini: bool,
    max_instances_per_subtask: int | None,
    categories_filter: tuple[str, ...] | None,
) -> tuple[list[str], LanguageSelection, tuple[str, ...], dict[tuple[LanguageCode, str], set[int]]]:
    """Filter saved ``selected_instance_keys`` strictly by explicit offline selectors while preserving order."""
    if max_instances_per_subtask is not None and max_instances_per_subtask < 1:
        raise ValueError("max_instances_per_subtask must be >= 1 when provided")
    known_categories = {spec.category for spec in C3_SUBTASK_SPECS}
    if categories_filter is not None:
        unknown = [cat for cat in categories_filter if cat not in known_categories]
        if unknown:
            raise ValueError(f"Unknown C3 subtask category filter(s): {unknown}")
        allowed_cats: set[str] | None = set(categories_filter)
    else:
        allowed_cats = None

    narrowed: list[str] = []
    subtask_counts: dict[tuple[LanguageCode, str], int] = {}
    selected_indices_by_subtask: dict[tuple[LanguageCode, str], set[int]] = {}
    needed_langs: set[LanguageCode] = set()
    needed_cats: list[str] = []
    seen_cats: set[str] = set()

    for key in saved_keys:
        spec = classify_c3_instance_key(key)
        item_index = int(key.rpartition("/")[2])
        if language in ("english", "chinese") and spec.language != language:
            continue
        if scope == "automatic" and spec.requires_manual_audio_judgment:
            continue
        if scope == "single_turn" and (spec.requires_manual_audio_judgment or spec.is_multiturn):
            continue
        if allowed_cats is not None and spec.category not in allowed_cats:
            continue
        if mini and item_index >= C3_MINI_PER_SUBTASK:
            continue
        pair = (spec.language, spec.category)
        current_count = subtask_counts.get(pair, 0)
        if max_instances_per_subtask is not None and current_count >= max_instances_per_subtask:
            continue
        subtask_counts[pair] = current_count + 1
        selected_indices_by_subtask.setdefault(pair, set()).add(item_index)
        narrowed.append(key)
        needed_langs.add(spec.language)
        if spec.category not in seen_cats:
            seen_cats.add(spec.category)
            needed_cats.append(spec.category)

    if not narrowed:
        raise ValueError("No saved C3 instances matched the requested offline filters")

    if needed_langs == {"english"}:
        needed_lang_sel: LanguageSelection = "english"
    elif needed_langs == {"chinese"}:
        needed_lang_sel = "chinese"
    else:
        needed_lang_sel = "all"
    return narrowed, needed_lang_sel, tuple(needed_cats), selected_indices_by_subtask


async def evaluate_saved_c3_output_dir_async(
    *,
    output_dir: Path,
    dataset_path: str | Path | None = None,
    language: LanguageSelection | None = None,
    scope: EvaluationScope | None = None,
    mini: bool = False,
    max_instances_per_subtask: int | None = None,
    categories_filter: tuple[str, ...] | None = None,
    strict_checksums: bool = True,
    judge_configs: tuple[C3JudgeConfig, ...] = (),
    manual_annotations_path: Path | None = None,
    judge_timeout_s: float = 180.0,
    run_judges: bool = True,
    judge_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, JsonValue]:
    """Offline evaluation / re-scoring of saved ``--c3-output-dir`` artifacts."""
    resolved_out = output_dir.expanduser()
    if resolved_out.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {output_dir}")
    resolved_out = resolved_out.resolve()

    preds_path = resolve_safe_output_path(resolved_out, PREDICTIONS_FILENAME)
    if not preds_path.is_file():
        raise FileNotFoundError(
            f"Missing {preds_path}; run `vllm bench serve --omni --dataset-name c3 --c3-output-dir ...` first"
        )

    run_json_path = resolve_safe_output_path(resolved_out, "run.json")
    allow_truncated_in_run = False
    saved_selected_keys: list[str] | None = None
    saved_effective_scope: EvaluationScope | None = None
    if run_json_path.is_file():
        raw_run = read_json_file(run_json_path)
        if not isinstance(raw_run, dict):
            raise ValueError(f"{run_json_path} must contain a JSON object")
        raw_allow_trunc = raw_run.get("allow_truncated", False)
        if type(raw_allow_trunc) is not bool:
            raise ValueError(f"Invalid allow_truncated in {run_json_path}")
        allow_truncated_in_run = raw_allow_trunc

        if "effective_scope" in raw_run:
            raw_eff_scope = raw_run["effective_scope"]
            if raw_eff_scope not in ("automatic", "single_turn", "full", "partial"):
                raise ValueError(f"Invalid effective_scope={raw_eff_scope!r} in {run_json_path}")
            saved_effective_scope = raw_eff_scope  # type: ignore[assignment]

        if "selected_instance_keys" in raw_run:
            raw_sel = raw_run["selected_instance_keys"]
            if not isinstance(raw_sel, list) or not raw_sel or any(not isinstance(k, str) for k in raw_sel):
                raise ValueError(f"Invalid selected_instance_keys in {run_json_path}")
            seen_saved: set[str] = set()
            validated_saved: list[str] = []
            for raw_k in raw_sel:
                k_str = str(raw_k)
                classify_c3_instance_key(k_str)
                if k_str in seen_saved:
                    raise ValueError(f"Duplicate key {k_str!r} in {run_json_path} selected_instance_keys")
                seen_saved.add(k_str)
                validated_saved.append(k_str)
            saved_selected_keys = validated_saved

    is_subset = mini or categories_filter is not None or max_instances_per_subtask is not None
    if scope == "partial" and not (is_subset or saved_effective_scope == "partial"):
        raise ValueError(
            "--scope partial requires at least one subset selector "
            "(--mini, --categories, or --max-instances-per-subtask)"
        )

    if saved_selected_keys is not None:
        base_scope: EvaluationScope = saved_effective_scope or "partial"
        if is_subset:
            effective_scope: EvaluationScope = "partial"
        elif scope is None:
            effective_scope = base_scope
        else:
            effective_scope = scope if _SCOPE_RANK[scope] <= _SCOPE_RANK[base_scope] else base_scope

        narrowed_keys, needed_lang, needed_cats, selected_indices_by_subtask = _narrow_saved_instance_keys(
            saved_selected_keys,
            language=language,
            scope=scope,
            mini=mini,
            max_instances_per_subtask=max_instances_per_subtask,
            categories_filter=categories_filter,
        )
        dataset_root = resolve_c3_dataset_root(dataset_path, language=needed_lang, strict_checksums=strict_checksums)
        candidate_instances = load_c3_instances(
            dataset_root,
            language=needed_lang,
            scope="full",
            categories_filter=needed_cats,
            selected_indices_by_subtask=selected_indices_by_subtask,
            enforce_expected_counts=(effective_scope != "partial"),
        )
        candidate_by_key = {inst.key: inst for inst in candidate_instances}
        missing_keys = [k for k in narrowed_keys if k not in candidate_by_key]
        if missing_keys:
            raise ValueError(
                f"Dataset at {dataset_root} is missing {len(missing_keys)} saved instance(s) from {run_json_path}: "
                f"{missing_keys[:5]}"
            )
        instances = [candidate_by_key[k] for k in narrowed_keys]
    else:
        fallback_lang: LanguageSelection = language or "all"
        fallback_scope: EvaluationScope = scope or "automatic"
        effective_scope = "partial" if is_subset else fallback_scope
        dataset_root = resolve_c3_dataset_root(dataset_path, language=fallback_lang, strict_checksums=strict_checksums)
        instances = load_c3_instances(
            dataset_root,
            language=fallback_lang,
            scope=fallback_scope,
            mini=mini,
            max_instances_per_subtask=max_instances_per_subtask,
            categories_filter=categories_filter,
            enforce_expected_counts=(effective_scope != "partial"),
        )

    identity = verify_c3_dataset_against_inventory(dataset_root, instances=instances, verify_audio_headers=True)
    if strict_checksums and not identity.matches_pinned_revision:
        raise ValueError(
            f"C3 dataset at {dataset_root} failed pinned SHA256SUMS verification "
            "(pass --no-strict-checksums only for synthetic/custom local fixtures)"
        )

    raw_preds = read_json_file(preds_path)
    if not isinstance(raw_preds, dict):
        raise ValueError(f"{preds_path} must contain a JSON object keyed by instance key")

    instances_by_key = {inst.key: inst for inst in instances}
    predictions_by_key: dict[str, dict[str, JsonValue]] = {}
    for key, entry in raw_preds.items():
        validate_safe_task_key(key)
        if key not in instances_by_key:
            continue
        if not isinstance(entry, dict) or entry.get("key") != key:
            raise ValueError(f"Malformed prediction entry for {key!r} in {preds_path}")
        inst = instances_by_key[key]
        turns = entry.get("turn_responses")
        src_shas = entry.get("source_audio_sha256")
        if (
            not isinstance(turns, list)
            or len(turns) != len(inst.user_turn_texts)
            or any(not isinstance(t, str) for t in turns)
        ):
            raise ValueError(f"Prediction {key!r} turn_responses count or type mismatch in {preds_path}")
        if not inst.requires_manual_audio_judgment and any(not str(t).strip() for t in turns):
            raise ValueError(f"Prediction {key!r} contains empty turn response text in {preds_path}")
        trunc_turns = entry.get("truncated_turns", [])
        if not isinstance(trunc_turns, list) or any(type(idx) is not int for idx in trunc_turns):
            raise ValueError(f"Prediction {key!r} has malformed truncated_turns in {preds_path}")
        if trunc_turns and not allow_truncated_in_run:
            raise ValueError(
                f"Prediction {key!r} has truncated_turns={trunc_turns} while run.json allow_truncated is False"
            )
        expected_src_shas = [identity.audio_sha256_by_relpath[rel] for rel in inst.audio_relpaths]
        if src_shas != expected_src_shas:
            raise ValueError(f"Prediction {key!r} source_audio_sha256 changed after generation")
        retained_rels = entry.get("retained_audio_relpaths", [])
        retained_shas = entry.get("retained_audio_sha256", [])
        if (
            not isinstance(retained_rels, list)
            or not isinstance(retained_shas, list)
            or len(retained_rels) != len(retained_shas)
            or any(not isinstance(r, str) for r in retained_rels)
            or any(not isinstance(s, str) for s in retained_shas)
        ):
            raise ValueError(f"Prediction {key!r} has inconsistent retained_audio metadata in {preds_path}")
        for rel_audio, exp_audio_sha in zip(retained_rels, retained_shas, strict=True):
            audio_disk_path = resolve_safe_output_path(resolved_out, str(rel_audio))
            if not audio_disk_path.is_file():
                raise FileNotFoundError(f"Retained audio file missing on disk for {key!r}: {audio_disk_path}")
            if compute_file_sha256(audio_disk_path) != str(exp_audio_sha):
                raise ValueError(f"On-disk retained audio SHA-256 mismatch for {key!r}: {audio_disk_path}")
        predictions_by_key[key] = entry

    raw_fails = load_failure_ledger(resolve_safe_output_path(resolved_out, FAILURES_FILENAME))
    scoped_fails = {k: v for k, v in raw_fails.items() if k in instances_by_key and k not in predictions_by_key}

    return await score_c3_predictions_async(
        instances=instances,
        effective_scope=effective_scope,
        predictions_by_key=predictions_by_key,
        failed_generations=scoped_fails,
        judge_configs=judge_configs,
        manual_annotations_path=manual_annotations_path,
        output_dir=resolved_out,
        judge_timeout_s=judge_timeout_s,
        run_judges=run_judges,
        judge_transport=judge_transport,
    )
