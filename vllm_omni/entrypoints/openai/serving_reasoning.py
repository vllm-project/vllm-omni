# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve reasoning metadata for Chat requests at their target stages."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TypedDict

from vllm.config.structured_outputs import StructuredOutputsConfig as VllmStructuredOutputsConfig
from vllm.reasoning import ReasoningParser, ReasoningParserManager

from vllm_omni.config.omni_config import BaseVllmOmniStageConfig


class EngineReasoningKwargs(TypedDict, total=False):
    reasoning_ended: bool | None
    reasoning_parser_kwargs: dict[str, object] | None
    stage_reasoning_parser_kwargs: dict[int, dict[str, object]] | None


def stage_reasoning_parser_name(stage_configs: object, stage_id: int) -> str | None:
    """Return the configured reasoning parser name for ``stage_id``, or ``None``."""
    if not isinstance(stage_id, int) or isinstance(stage_id, bool):
        return None
    if not isinstance(stage_configs, Sequence) or not 0 <= stage_id < len(stage_configs):
        return None
    stage_cfg = stage_configs[stage_id]
    if isinstance(stage_cfg, Mapping):
        soc = stage_cfg.get("structured_outputs_config")
        if soc is None:
            engine_args = stage_cfg.get("engine_args")
            soc = engine_args.get("structured_outputs_config") if isinstance(engine_args, Mapping) else None
    else:
        soc = getattr(stage_cfg, "structured_outputs_config", None)
        if soc is None:
            engine_args = getattr(stage_cfg, "engine_args", None)
            soc = getattr(engine_args, "structured_outputs_config", None)
    if isinstance(soc, VllmStructuredOutputsConfig):
        return soc.reasoning_parser
    if isinstance(soc, Mapping) and isinstance(soc.get("reasoning_parser"), str):
        return soc["reasoning_parser"]
    if isinstance(stage_cfg, BaseVllmOmniStageConfig):
        return ""
    return None


def extract_prompt_token_ids(engine_prompt: object) -> Sequence[int] | None:
    """Return ``prompt_token_ids`` by identity when it is a non-string sequence."""
    if not isinstance(engine_prompt, Mapping):
        return None
    token_ids = engine_prompt.get("prompt_token_ids")
    if isinstance(token_ids, Sequence) and not isinstance(token_ids, (str, bytes)):
        return token_ids
    return None


def _pack_reasoning_parser_kwargs(
    raw_kwargs: dict[str, object] | None,
    *,
    resolve_chat_template_kwargs: Callable[[], dict[str, object]] | None = None,
    narrow_chat_template_kwargs: Callable[[dict[str, object]], dict[str, object]] | None = None,
) -> dict[str, object]:
    effective = (
        raw_kwargs
        if raw_kwargs is not None
        else (resolve_chat_template_kwargs() if resolve_chat_template_kwargs is not None else {})
    )
    narrowed = narrow_chat_template_kwargs(effective) if narrow_chat_template_kwargs is not None else effective
    return {"chat_template_kwargs": narrowed}


def resolve_engine_reasoning_kwargs(
    stage_configs: object,
    target_stage_id: int,
    frontend_parser_cls: type[ReasoningParser] | None,
    frontend_reasoning_parser: ReasoningParser | None,
    grammar_from_parser: bool,
    chat_template_kwargs: dict[str, object] | None,
    *,
    resolve_chat_template_kwargs: Callable[[], dict[str, object]] | None = None,
    narrow_chat_template_kwargs: Callable[[dict[str, object]], dict[str, object]] | None = None,
    get_prompt_token_ids: Callable[[], Sequence[int] | None] | None = None,
) -> EngineReasoningKwargs:
    """Let the stage decide when reasoning ends unless parsers agree or the grammar takes precedence."""
    stage_parser_name = stage_reasoning_parser_name(stage_configs, target_stage_id)
    if stage_parser_name == "":
        return {"reasoning_ended": True} if grammar_from_parser else {}
    stage_differs = False
    if stage_parser_name:
        try:
            stage_cls = ReasoningParserManager.get_reasoning_parser(stage_parser_name)
        except KeyError:
            stage_cls = None
        stage_differs = frontend_parser_cls is None or stage_cls is not frontend_parser_cls
    if stage_differs or frontend_reasoning_parser is not None:
        out: EngineReasoningKwargs = {
            "reasoning_parser_kwargs": _pack_reasoning_parser_kwargs(
                chat_template_kwargs,
                resolve_chat_template_kwargs=resolve_chat_template_kwargs,
                narrow_chat_template_kwargs=narrow_chat_template_kwargs,
            )
        }
        if grammar_from_parser:
            out["reasoning_ended"] = True
        elif not stage_differs and frontend_reasoning_parser is not None and get_prompt_token_ids is not None:
            prompt_token_ids = get_prompt_token_ids()
            if prompt_token_ids is not None:
                out["reasoning_ended"] = frontend_reasoning_parser.is_reasoning_end(prompt_token_ids)
        return out
    return {"reasoning_ended": True} if grammar_from_parser else {}


def resolve_downstream_stage_reasoning_parser_kwargs(
    stage_configs: object,
    entry_stage_id: int,
    sampling_params_list: Sequence[object],
    frontend_reasoning_parser: ReasoningParser | None,
    chat_template_kwargs: dict[str, object] | None,
    *,
    resolve_chat_template_kwargs: Callable[[], dict[str, object]] | None = None,
    narrow_chat_template_kwargs: Callable[[dict[str, object]], dict[str, object]] | None = None,
) -> dict[int, dict[str, object]] | None:
    """Map downstream structured-output stage IDs to effective parser kwargs."""
    packed: dict[str, object] | None = None
    stage_kwargs: dict[int, dict[str, object]] = {}
    for stage_id, sp in enumerate(sampling_params_list):
        if stage_id == entry_stage_id or getattr(sp, "structured_outputs", None) is None:
            continue
        stage_parser_name = stage_reasoning_parser_name(stage_configs, stage_id)
        if stage_parser_name or (stage_parser_name is None and frontend_reasoning_parser is not None):
            if packed is None:
                packed = _pack_reasoning_parser_kwargs(
                    chat_template_kwargs,
                    resolve_chat_template_kwargs=resolve_chat_template_kwargs,
                    narrow_chat_template_kwargs=narrow_chat_template_kwargs,
                )
            stage_kwargs[stage_id] = dict(packed)
    return stage_kwargs or None
