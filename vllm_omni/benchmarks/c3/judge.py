# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see vllm_omni/benchmarks/c3/LICENSE).
"""OpenAI-compatible concurrent LLM judge runner and manual annotation loader for C3."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
from pydantic import JsonValue

from vllm_omni.benchmarks.c3.dataset import (
    SAFE_TASK_KEY_RE,
    C3InstanceRecord,
    classify_c3_instance_key,
    validate_safe_task_key,
)
from vllm_omni.benchmarks.c3.io import (
    append_jsonl_record,
    compute_file_sha256,
    read_json_file,
    read_jsonl_records,
    resolve_safe_output_path,
    unlink_safe_output_path,
    write_json_safe,
)
from vllm_omni.benchmarks.c3.prompts import (
    C3_PINNED_PROMPT_BUNDLE_SHA256,
    build_c3_judge_messages,
    parse_c3_judge_verdict,
)
from vllm_omni.benchmarks.http_utils import (
    build_httpx_client_limits,
    is_retryable_http_status,
    resolve_openai_api_url,
    sanitize_endpoint_origin,
    unwrap_api_key,
    validate_http_endpoint_url,
)

logger = logging.getLogger(__name__)

RESERVED_JUDGE_NAMES: frozenset[str] = frozenset({"manual", "unjudged"})

JUDGMENTS_FILENAME = "judgments.json"
JUDGMENTS_JOURNAL_FILENAME = "judgments.jsonl"
JUDGE_MANIFEST_FILENAME = "judge_manifest.json"
JUDGE_FAILURES_FILENAME = "judge_failures.json"

JudgeRequestProfile = Literal["auto", "standard", "qwen3"]
EffectiveJudgeProfile = Literal["standard", "qwen3"]


def resolve_effective_judge_profile(
    requested_profile: JudgeRequestProfile,
    model_id: str,
) -> EffectiveJudgeProfile:
    if requested_profile != "auto":
        return requested_profile
    lower = model_id.lower()
    if "qwen3" in lower:
        return "qwen3"
    return "standard"


def compute_judge_config_sha256(
    *,
    name: str,
    model: str,
    model_revision: str | None,
    base_url: str,
    effective_profile: EffectiveJudgeProfile,
    enable_thinking: bool | None,
    temperature: float,
    max_tokens: int,
    seed: int | None,
) -> str:
    canonical = {
        "name": name,
        "model": model,
        "model_revision": model_revision,
        "base_url": sanitize_endpoint_origin(base_url, preserve_path=True),
        "effective_profile": effective_profile,
        "enable_thinking": enable_thinking,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": seed,
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def compute_prediction_sha256(prediction_record: dict[str, JsonValue]) -> str:
    raw_turns = prediction_record.get("turn_responses")
    raw_audio = prediction_record.get("source_audio_sha256")
    if not isinstance(raw_turns, list) or not all(isinstance(t, str) for t in raw_turns):
        raise ValueError("Malformed turn_responses in prediction record")
    if not isinstance(raw_audio, list) or not all(isinstance(s, str) for s in raw_audio):
        raise ValueError("Malformed source_audio_sha256 in prediction record")
    canonical = {
        "key": prediction_record.get("key"),
        "turn_responses": raw_turns,
        "source_audio_sha256": raw_audio,
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def format_judge_failure_id(judge_name: str, instance_key: str) -> str:
    """Format ``<judge_name>::<instance_key>`` (instance keys never contain ``:``)."""
    cleaned_judge = judge_name.strip()
    if not cleaned_judge:
        raise ValueError("judge_name must be non-empty")
    validate_safe_task_key(instance_key)
    return f"{cleaned_judge}::{instance_key}"


def parse_judge_failure_id(failure_id: str) -> tuple[str, str] | None:
    """Parse ``<judge_name>::<instance_key>`` via ``rsplit('::', 1)`` to preserve ``team::judge`` names."""
    if not isinstance(failure_id, str) or "::" not in failure_id:
        return None
    judge_name, instance_key = failure_id.rsplit("::", 1)
    cleaned_judge = judge_name.strip()
    if not cleaned_judge or judge_name != cleaned_judge:
        return None
    if cleaned_judge.lower() in RESERVED_JUDGE_NAMES:
        raise ValueError(f"Reserved judge name {cleaned_judge!r} is not permitted in judge_failures.json")
    if not SAFE_TASK_KEY_RE.fullmatch(instance_key) or ".." in instance_key or "//" in instance_key:
        return None
    return cleaned_judge, instance_key


@dataclass(frozen=True, kw_only=True)
class C3JudgeConfig:
    name: str
    model: str
    base_url: str
    api_key: str = field(default="EMPTY", repr=False)
    api_key_env: str | None = None
    model_revision: str | None = None
    request_profile: JudgeRequestProfile = "auto"
    enable_thinking: bool | None = None
    temperature: float = 0.0
    max_tokens: int = 2048
    seed: int | None = 1
    max_concurrency: int = 8

    def __post_init__(self) -> None:
        cleaned_name = self.name.strip()
        cleaned_model = self.model.strip()
        if not cleaned_name:
            raise ValueError("Judge name must be non-empty")
        if cleaned_name.lower() in RESERVED_JUDGE_NAMES:
            raise ValueError(f"Judge name {cleaned_name!r} is reserved for manual/unjudged sentinel reporting")
        if not cleaned_model:
            raise ValueError(f"Judge {cleaned_name!r} model must be non-empty")
        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "model", cleaned_model)
        validate_http_endpoint_url(self.base_url, label=f"judge[{cleaned_name}].base_url")
        if self.max_tokens < 1:
            raise ValueError(f"Judge {cleaned_name!r} max_tokens must be >= 1")
        if self.max_concurrency < 1:
            raise ValueError(f"Judge {cleaned_name!r} max_concurrency must be >= 1")
        if self.effective_profile == "standard" and self.enable_thinking is not None:
            raise ValueError(
                f"Judge {cleaned_name!r} sets enable_thinking={self.enable_thinking}, "
                "which is not supported when request_profile resolved to 'standard'"
            )

    @property
    def effective_profile(self) -> EffectiveJudgeProfile:
        return resolve_effective_judge_profile(self.request_profile, self.model)

    @property
    def effective_chat_template_kwargs(self) -> dict[str, JsonValue] | None:
        if self.effective_profile == "qwen3" and self.enable_thinking is not None:
            return {"enable_thinking": self.enable_thinking}
        return None

    @property
    def canonical_base_url(self) -> str:
        return sanitize_endpoint_origin(self.base_url, preserve_path=True)

    @property
    def config_sha256(self) -> str:
        return compute_judge_config_sha256(
            name=self.name,
            model=self.model,
            model_revision=self.model_revision,
            base_url=self.canonical_base_url,
            effective_profile=self.effective_profile,
            enable_thinking=self.enable_thinking,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=self.seed,
        )

    def resolve_headers(self) -> dict[str, str]:
        token = unwrap_api_key(self.api_key)
        if self.api_key_env is not None:
            env_name = self.api_key_env.strip()
            if not env_name:
                raise ValueError(f"Judge {self.name!r} api_key_env must be non-empty when set")
            env_secret = os.environ.get(env_name)
            if not env_secret:
                raise ValueError(f"Judge {self.name!r} environment variable {env_name!r} is not set or empty")
            token = env_secret
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token or 'EMPTY'}",
        }

    def to_public_metadata(self) -> dict[str, JsonValue]:
        return {
            "name": self.name,
            "model": self.model,
            "model_revision": self.model_revision,
            "base_url": self.canonical_base_url,
            "request_profile": self.request_profile,
            "effective_profile": self.effective_profile,
            "enable_thinking": self.enable_thinking,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "config_sha256": self.config_sha256,
        }


def load_c3_judge_configs(config_path: Path) -> tuple[C3JudgeConfig, ...]:
    """Load single-judge or multi-judge configuration JSON."""
    if config_path.expanduser().is_symlink():
        raise ValueError(f"Judge config path must not be a symlink: {config_path}")
    raw = read_json_file(config_path.expanduser().resolve())
    if isinstance(raw, dict) and "judges" in raw:
        raw_list = raw["judges"]
    elif isinstance(raw, list):
        raw_list = raw
    elif isinstance(raw, dict):
        raw_list = [raw]
    else:
        raise ValueError(f"Expected JSON object or list in {config_path}")

    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"Judge configuration in {config_path} must declare at least one judge")

    configs: list[C3JudgeConfig] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise ValueError(f"Judge entry #{idx} in {config_path} must be a JSON object")
        name = str(item.get("name") or "").strip()
        model = str(item.get("model") or "").strip()
        base_url = str(item.get("base_url") or "").strip()
        decoding = item.get("decoding") if isinstance(item.get("decoding"), dict) else {}
        assert isinstance(decoding, dict)
        temp_raw = decoding.get("temperature", item.get("temperature", 0.0))
        max_tok_raw = decoding.get("max_tokens", item.get("max_tokens", 2048))
        seed_raw = decoding.get("seed", item.get("seed", 1))
        req_prof_raw = str(item.get("request_profile", "auto")).strip()
        if req_prof_raw not in ("auto", "standard", "qwen3"):
            raise ValueError(f"Invalid request_profile={req_prof_raw!r} for judge {name!r}")
        req_prof: JudgeRequestProfile = (
            "qwen3" if req_prof_raw == "qwen3" else ("standard" if req_prof_raw == "standard" else "auto")
        )
        think_raw = item.get("enable_thinking")
        if think_raw is not None and type(think_raw) is not bool:
            raise ValueError(f"Judge {name!r} enable_thinking must be boolean or null")
        conc_raw = item.get("max_concurrency", 8)
        if type(conc_raw) is not int or conc_raw < 1:
            raise ValueError(f"Judge {name!r} max_concurrency must be a positive integer")
        if type(max_tok_raw) is not int or max_tok_raw < 1:
            raise ValueError(f"Judge {name!r} max_tokens must be a positive integer")
        if not isinstance(temp_raw, int | float) or isinstance(temp_raw, bool):
            raise ValueError(f"Judge {name!r} temperature must be numeric")
        if seed_raw is not None and type(seed_raw) is not int:
            raise ValueError(f"Judge {name!r} seed must be an integer or null")

        cfg = C3JudgeConfig(
            name=name,
            model=model,
            base_url=base_url,
            api_key=str(item.get("api_key", "EMPTY")),
            api_key_env=str(item["api_key_env"]) if isinstance(item.get("api_key_env"), str) else None,
            model_revision=str(item["model_revision"]) if isinstance(item.get("model_revision"), str) else None,
            request_profile=req_prof,
            enable_thinking=think_raw,
            temperature=float(temp_raw),
            max_tokens=max_tok_raw,
            seed=seed_raw,
            max_concurrency=conc_raw,
        )
        if cfg.name in seen_names:
            raise ValueError(f"Duplicate judge name {cfg.name!r} in {config_path}")
        seen_names.add(cfg.name)
        configs.append(cfg)
    return tuple(configs)


def load_validated_manual_annotations(
    annotations_path: Path,
    instances_by_key: dict[str, C3InstanceRecord],
    predictions_by_key: dict[str, dict[str, JsonValue]],
    *,
    output_dir: Path | None = None,
) -> tuple[dict[str, bool], dict[str, JsonValue]]:
    """Validate a C3 manual-annotations JSON file and return ``(verdicts_by_key, metadata)``."""
    if annotations_path.expanduser().is_symlink():
        raise ValueError(f"Manual annotations path must not be a symlink: {annotations_path}")
    raw = read_json_file(annotations_path.expanduser().resolve())
    if not isinstance(raw, dict):
        raise ValueError(f"Manual annotations file {annotations_path} must contain a JSON object")

    annotator: str | None = str(raw["annotator"]).strip() if isinstance(raw.get("annotator"), str) else None
    if "annotations" in raw:
        entries = raw["annotations"]
        if not isinstance(entries, dict):
            raise ValueError(f"'annotations' in {annotations_path} must be a JSON object mapping task keys to entries")
    else:
        entries = {k: v for k, v in raw.items() if k not in ("annotator", "schema_version", "notes")}

    verdicts: dict[str, bool] = {}
    total_entries = 0
    for key, item in entries.items():
        total_entries += 1
        spec = classify_c3_instance_key(key)
        if not spec.requires_manual_audio_judgment:
            raise ValueError(
                f"Manual annotation key {key!r} in {annotations_path} targets an automatic LLM-judged task"
            )
        if not isinstance(item, dict):
            raise ValueError(f"Manual annotation entry for {key!r} must be a JSON object")
        raw_sha = item.get("audio_sha256")
        if not isinstance(raw_sha, str) or len(raw_sha) != 64:
            raise ValueError(f"Manual annotation entry for {key!r} requires a 64-hex audio_sha256")
        raw_verdict = item.get("verdict")
        if type(raw_verdict) is bool:
            verdict_bool = raw_verdict
        elif isinstance(raw_verdict, str):
            verdict_bool = parse_c3_judge_verdict(raw_verdict, spec.language)
        else:
            raise ValueError(f"Manual annotation verdict for {key!r} must be boolean or valid C3 verdict text")

        if key not in instances_by_key:
            continue
        pred = predictions_by_key.get(key)
        if pred is None:
            raise ValueError(f"Manual annotation key {key!r} has no generated prediction")
        retained_shas = pred.get("retained_audio_sha256")
        if not isinstance(retained_shas, list) or not retained_shas or retained_shas[0] != raw_sha:
            raise ValueError(
                f"Manual annotation audio_sha256 mismatch for {key!r}: "
                f"annotation={raw_sha!r}, prediction={retained_shas!r}"
            )
        if output_dir is not None:
            retained_rels = pred.get("retained_audio_relpaths")
            if not isinstance(retained_rels, list) or not retained_rels or not isinstance(retained_rels[0], str):
                raise ValueError(f"Manual annotation key {key!r} is missing retained_audio_relpaths in prediction")
            on_disk_audio = resolve_safe_output_path(output_dir, retained_rels[0])
            if not on_disk_audio.is_file():
                raise FileNotFoundError(f"Retained audio file missing on disk for {key!r}: {on_disk_audio}")
            if compute_file_sha256(on_disk_audio) != raw_sha:
                raise ValueError(f"On-disk retained audio SHA-256 mismatch for {key!r}: {on_disk_audio}")
        verdicts[key] = verdict_bool

    meta: dict[str, JsonValue] = {
        "annotator": annotator,
        "total_entries_in_file": total_entries,
        "applied_count": len(verdicts),
    }
    return verdicts, meta


def _verify_saved_judge_entry(entry: dict[str, JsonValue], *, source_label: str) -> None:
    name = entry.get("name")
    model = entry.get("model")
    base_url = entry.get("base_url")
    eff_prof = entry.get("effective_profile")
    enable_thinking = entry.get("enable_thinking")
    temp = entry.get("temperature")
    max_tok = entry.get("max_tokens")
    seed = entry.get("seed")
    saved_sha = entry.get("config_sha256")
    model_rev = entry.get("model_revision")
    if (
        not isinstance(name, str)
        or not name.strip()
        or name.strip().lower() in RESERVED_JUDGE_NAMES
        or not isinstance(model, str)
        or not model.strip()
        or not isinstance(base_url, str)
        or eff_prof not in ("standard", "qwen3")
        or (enable_thinking is not None and type(enable_thinking) is not bool)
        or not isinstance(temp, int | float)
        or isinstance(temp, bool)
        or type(max_tok) is not int
        or (seed is not None and type(seed) is not int)
        or (model_rev is not None and not isinstance(model_rev, str))
        or not isinstance(saved_sha, str)
    ):
        raise ValueError(f"Malformed judge metadata entry in {source_label}")
    if eff_prof == "standard" and enable_thinking is not None:
        raise ValueError(
            f"Judge metadata ({name!r}) in {source_label} sets enable_thinking={enable_thinking} "
            "under 'standard' profile"
        )
    canonical_url = sanitize_endpoint_origin(validate_http_endpoint_url(base_url), preserve_path=True)
    if canonical_url != base_url:
        raise ValueError(f"Tampered judge manifest base_url={base_url!r} in {source_label}")
    prof_lit: EffectiveJudgeProfile = "qwen3" if eff_prof == "qwen3" else "standard"
    expected_sha = compute_judge_config_sha256(
        name=name,
        model=model,
        model_revision=model_rev,
        base_url=canonical_url,
        effective_profile=prof_lit,
        enable_thinking=enable_thinking,
        temperature=float(temp),
        max_tokens=max_tok,
        seed=seed,
    )
    if saved_sha != expected_sha:
        raise ValueError(f"Tampered judge config_sha256 for {name!r} in {source_label}")


def read_validated_judge_manifest(output_dir: Path) -> tuple[dict[str, dict[str, JsonValue]], list[str]]:
    manifest_path = resolve_safe_output_path(output_dir, JUDGE_MANIFEST_FILENAME)
    if not manifest_path.is_file():
        return {}, []
    raw = read_json_file(manifest_path)
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != 1
        or raw.get("prompt_bundle_sha256") != C3_PINNED_PROMPT_BUNDLE_SHA256
        or not isinstance(raw.get("judges"), list)
    ):
        raise ValueError(f"Malformed or incompatible {manifest_path}")
    judges_list = raw["judges"]
    assert isinstance(judges_list, list)
    by_name: dict[str, dict[str, JsonValue]] = {}
    ordered: list[str] = []
    for item in judges_list:
        if not isinstance(item, dict):
            raise ValueError(f"Malformed judge entry in {manifest_path}")
        _verify_saved_judge_entry(item, source_label=str(manifest_path))
        jname = str(item["name"])
        if jname in by_name:
            raise ValueError(f"Duplicate judge {jname!r} in {manifest_path}")
        by_name[jname] = item
        ordered.append(jname)
    return by_name, ordered


def load_validated_verdict_rows(
    output_dir: Path,
    instances_by_key: dict[str, C3InstanceRecord],
    predictions_by_key: dict[str, dict[str, JsonValue]],
    *,
    expected_judges: tuple[C3JudgeConfig, ...] = (),
    manifest_shas: dict[str, str] | None = None,
) -> list[dict[str, JsonValue]]:
    judgments_path = resolve_safe_output_path(output_dir, JUDGMENTS_FILENAME)
    journal_path = resolve_safe_output_path(output_dir, JUDGMENTS_JOURNAL_FILENAME)
    raw_rows: list[JsonValue] = []
    if judgments_path.is_file():
        loaded = read_json_file(judgments_path)
        if not isinstance(loaded, list):
            raise ValueError(f"{judgments_path} must contain a JSON list")
        raw_rows.extend(loaded)
    if journal_path.is_file():
        raw_rows.extend(read_jsonl_records(journal_path))
    if not raw_rows:
        return []

    expected_sha_by_name = {cfg.name: cfg.config_sha256 for cfg in expected_judges}
    deduped: dict[tuple[str, str], dict[str, JsonValue]] = {}
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError(f"Malformed verdict record in {output_dir}")
        key = row.get("key")
        jname = row.get("judge_name")
        jsha = row.get("judge_config_sha256")
        correct = row.get("correct")
        raw_out = row.get("raw_judge_output")
        pred_sha = row.get("prediction_sha256")
        prompt_sha = row.get("prompt_sha256")
        if (
            not isinstance(key, str)
            or not isinstance(jname, str)
            or not jname.strip()
            or jname.strip() != jname
            or jname.lower() in RESERVED_JUDGE_NAMES
            or not isinstance(jsha, str)
            or type(correct) is not bool
            or not isinstance(raw_out, str)
            or not isinstance(pred_sha, str)
            or not isinstance(prompt_sha, str)
        ):
            raise ValueError(f"Malformed verdict fields for {key!r} in {output_dir}")
        validate_safe_task_key(key)
        if jname in expected_sha_by_name and jsha != expected_sha_by_name[jname]:
            raise ValueError(f"Saved verdict judge_config_sha256 conflicts with supplied config for judge {jname!r}")
        if manifest_shas and jname in manifest_shas and jsha != manifest_shas[jname]:
            raise ValueError(f"Saved verdict judge_config_sha256 conflicts with judge_manifest.json for {jname!r}")

        if key in instances_by_key:
            inst = instances_by_key[key]
            if inst.requires_manual_audio_judgment:
                raise ValueError(f"Automatic verdict row illegally targets manual task {key!r}")
            pred = predictions_by_key.get(key)
            if pred is None:
                raise ValueError(f"Verdict row {key!r} has no matching prediction")
            if pred_sha != compute_prediction_sha256(pred):
                raise ValueError(f"Verdict row {key!r} prediction_sha256 does not match saved prediction")
            turns = pred.get("turn_responses")
            assert isinstance(turns, list)
            _, expected_prompt_sha = build_c3_judge_messages(inst, [str(t) for t in turns])
            if prompt_sha != expected_prompt_sha:
                raise ValueError(f"Verdict row {key!r} prompt_sha256 does not match pinned C3 judge template")
            if parse_c3_judge_verdict(raw_out, inst.language) != correct:
                raise ValueError(f"Verdict row {key!r} boolean 'correct' disagrees with raw_judge_output")

        deduped[(key, jname)] = row
    return [deduped[pair] for pair in sorted(deduped)]


def load_failure_ledger(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    raw = read_json_file(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Failure ledger {path} must contain a JSON object")
    return {str(k): str(v) for k, v in raw.items()}


async def _query_single_judge_verdict(
    http_client: httpx.AsyncClient,
    judge_cfg: C3JudgeConfig,
    headers: dict[str, str],
    instance: C3InstanceRecord,
    prediction_record: dict[str, JsonValue],
    *,
    max_attempts: int = 4,
) -> dict[str, JsonValue]:
    raw_turns = prediction_record.get("turn_responses")
    if not isinstance(raw_turns, list) or not all(isinstance(t, str) for t in raw_turns):
        raise ValueError(f"Prediction {instance.key} lacks valid turn_responses")
    messages, prompt_sha = build_c3_judge_messages(instance, [str(t) for t in raw_turns])
    chat_url = resolve_openai_api_url(judge_cfg.base_url, "/chat/completions")

    payload: dict[str, JsonValue] = {
        "model": judge_cfg.model,
        "messages": [dict(m) for m in messages],
        "temperature": judge_cfg.temperature,
        "max_tokens": judge_cfg.max_tokens,
    }
    if judge_cfg.seed is not None:
        payload["seed"] = judge_cfg.seed
    tpl_kwargs = judge_cfg.effective_chat_template_kwargs
    if tpl_kwargs is not None:
        payload["chat_template_kwargs"] = tpl_kwargs

    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            resp = await http_client.post(chat_url, json=payload, headers=headers)
            if resp.status_code == 200:
                body = resp.json()
                choice = body["choices"][0]
                finish_reason = choice.get("finish_reason")
                if finish_reason != "stop":
                    raise RuntimeError(
                        f"Judge {judge_cfg.name!r} returned non-stop finish_reason={finish_reason!r} on {instance.key}"
                    )
                raw_content = str(choice["message"]["content"])
                is_correct = parse_c3_judge_verdict(raw_content, instance.language)
                return {
                    "key": instance.key,
                    "judge_name": judge_cfg.name,
                    "judge_model": judge_cfg.model,
                    "judge_config_sha256": judge_cfg.config_sha256,
                    "prediction_sha256": compute_prediction_sha256(prediction_record),
                    "prompt_sha256": prompt_sha,
                    "raw_judge_output": raw_content,
                    "correct": is_correct,
                }
            if is_retryable_http_status(resp.status_code) and attempt + 1 < max_attempts:
                await asyncio.sleep(0.2 * (2**attempt))
                continue
            raise RuntimeError(f"HTTP {resp.status_code} from {chat_url}: {resp.text[:300]}")
        except httpx.TransportError as exc:
            last_error = exc
            if attempt + 1 < max_attempts:
                await asyncio.sleep(0.2 * (2**attempt))
                continue
            raise RuntimeError(f"Judge transport error from {chat_url}: {exc}") from exc
    raise RuntimeError(f"Judge {judge_cfg.name!r} exhausted retries on {instance.key}: {last_error}")


async def run_c3_judges_async(
    instances: list[C3InstanceRecord],
    predictions_by_key: dict[str, dict[str, JsonValue]],
    judge_configs: tuple[C3JudgeConfig, ...],
    *,
    output_dir: Path | None = None,
    timeout_s: float = 180.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[dict[str, JsonValue]], dict[str, str]]:
    """Run all configured C3 LLM judges concurrently with incremental ``.jsonl`` -> ``.json`` checkpointing."""
    headers_by_judge = {jcfg.name: jcfg.resolve_headers() for jcfg in judge_configs}
    instances_by_key = {inst.key: inst for inst in instances}

    existing_rows: list[dict[str, JsonValue]] = []
    judge_failures: dict[str, str] = {}
    if output_dir is not None:
        manifest_map, manifest_order = await asyncio.to_thread(read_validated_judge_manifest, output_dir)
        for jcfg in judge_configs:
            if jcfg.name in manifest_map and manifest_map[jcfg.name].get("config_sha256") != jcfg.config_sha256:
                raise ValueError(
                    f"Judge {jcfg.name!r} configuration conflicts with saved {output_dir / JUDGE_MANIFEST_FILENAME}"
                )
            if jcfg.name not in manifest_map:
                manifest_map[jcfg.name] = jcfg.to_public_metadata()
                manifest_order.append(jcfg.name)
        manifest_payload: dict[str, JsonValue] = {
            "schema_version": 1,
            "prompt_bundle_sha256": C3_PINNED_PROMPT_BUNDLE_SHA256,
            "judges": [manifest_map[n] for n in manifest_order],
        }
        await asyncio.to_thread(write_json_safe, output_dir, JUDGE_MANIFEST_FILENAME, manifest_payload)
        manifest_shas = {name: str(meta["config_sha256"]) for name, meta in manifest_map.items()}
        existing_rows = await asyncio.to_thread(
            load_validated_verdict_rows,
            output_dir,
            instances_by_key,
            predictions_by_key,
            expected_judges=judge_configs,
            manifest_shas=manifest_shas,
        )
        failures_path = resolve_safe_output_path(output_dir, JUDGE_FAILURES_FILENAME)
        judge_failures = await asyncio.to_thread(load_failure_ledger, failures_path)

    verdict_map: dict[tuple[str, str], dict[str, JsonValue]] = {
        (str(r["key"]), str(r["judge_name"])): r for r in existing_rows
    }
    for fid in list(judge_failures):
        parsed = parse_judge_failure_id(fid)
        if parsed is None or (parsed[1], parsed[0]) in verdict_map:
            judge_failures.pop(fid, None)

    auto_instances = [
        inst for inst in instances if (not inst.requires_manual_audio_judgment) and inst.key in predictions_by_key
    ]
    total_conc = sum(j.max_concurrency for j in judge_configs)
    checkpoint_lock = asyncio.Lock()

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s),
        limits=build_httpx_client_limits(total_conc),
        transport=transport,
    ) as http_client:

        async def _run_single_judge(jcfg: C3JudgeConfig) -> None:
            pending = [inst for inst in auto_instances if (inst.key, jcfg.name) not in verdict_map]
            if not pending:
                return
            sem = asyncio.Semaphore(jcfg.max_concurrency)
            j_headers = headers_by_judge[jcfg.name]

            async def _judge_one(inst: C3InstanceRecord) -> None:
                fid = format_judge_failure_id(jcfg.name, inst.key)
                async with sem:
                    try:
                        row = await _query_single_judge_verdict(
                            http_client,
                            jcfg,
                            j_headers,
                            inst,
                            predictions_by_key[inst.key],
                        )
                    except Exception as exc:  # noqa: BLE001
                        async with checkpoint_lock:
                            judge_failures[fid] = f"{type(exc).__name__}: {exc}"
                            if output_dir is not None:
                                snap_fail: dict[str, JsonValue] = dict(judge_failures)
                                await asyncio.to_thread(write_json_safe, output_dir, JUDGE_FAILURES_FILENAME, snap_fail)
                        logger.warning("C3 judge %s failed on %s: %s", jcfg.name, inst.key, exc)
                        return

                    async with checkpoint_lock:
                        verdict_map[(inst.key, jcfg.name)] = row
                        judge_failures.pop(fid, None)
                        if output_dir is not None:
                            await asyncio.to_thread(
                                append_jsonl_record,
                                output_dir,
                                JUDGMENTS_JOURNAL_FILENAME,
                                row,
                            )

            await asyncio.gather(*(_judge_one(inst) for inst in pending))

        try:
            await asyncio.gather(*(_run_single_judge(jcfg) for jcfg in judge_configs))
        finally:
            ordered_all: list[JsonValue] = [verdict_map[pair] for pair in sorted(verdict_map)]
            if output_dir is not None:
                await asyncio.to_thread(write_json_safe, output_dir, JUDGMENTS_FILENAME, ordered_all)
                await asyncio.to_thread(unlink_safe_output_path, output_dir, JUDGMENTS_JOURNAL_FILENAME)
                if judge_failures:
                    final_fail: dict[str, JsonValue] = dict(judge_failures)
                    await asyncio.to_thread(write_json_safe, output_dir, JUDGE_FAILURES_FILENAME, final_fail)
                else:
                    await asyncio.to_thread(unlink_safe_output_path, output_dir, JUDGE_FAILURES_FILENAME)

    active_names = {j.name for j in judge_configs}
    selected_rows = [
        verdict_map[pair] for pair in sorted(verdict_map) if pair[0] in instances_by_key and pair[1] in active_names
    ]
    scoped_failures: dict[str, str] = {}
    for fid, reason in judge_failures.items():
        parsed = parse_judge_failure_id(fid)
        if parsed is not None and parsed[0] in active_names and parsed[1] in instances_by_key:
            if (parsed[1], parsed[0]) not in verdict_map:
                scoped_failures[fid] = reason
    return selected_rows, scoped_failures
