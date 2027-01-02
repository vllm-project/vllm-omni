# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One-pass greedy verbatim verification for MiniCPM-o 5.5 turn TTS.

When a turn-mode TTS prompt ends with ``<|tts_bos|>`` and uses deterministic
greedy decoding (``temperature == 0``), verifying the user's text as a draft in
a single prefill pass (``max_tokens=1, prompt_logprobs=1``) checks every token's
exact argmax and the terminal stop token while producing Thinker prefill hidden
states for ``llm2tts``. This guarantees verified greedy text (BF16 prefill
hidden states may differ slightly from step-by-step autoregressive decode). Any
token mismatch or unsupported terminal stop token aborts the verification
request and transparently falls back to normal autoregressive generation.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from copy import copy
from typing import Any

from vllm.logger import init_logger

from vllm_omni.entrypoints.client_request_state import InternalAttemptCancelled
from vllm_omni.model_executor.models.minicpmo_4_5.config import read_bool_flag
from vllm_omni.model_executor.models.minicpmo_5_5 import TURN_TTS_BOS_ID, TURN_TTS_STOP_IDS
from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import (
    MINICPMO55_ARCH,
    MINICPMO55_VERIFIED_DRAFT_START_KEY,
)

logger = init_logger(__name__)

_DEFAULT_MAX_DRAFT_TOKENS = 128


def _stage0_additional_config(engine_client: Any) -> Mapping[str, Any]:
    stage_configs = getattr(engine_client, "stage_configs", None) or ()
    if not stage_configs:
        return {}
    stage0 = stage_configs[0]
    for owner in (
        getattr(stage0, "runtime_config", None),
        getattr(stage0, "engine_args", None),
        stage0,
    ):
        cfg = getattr(owner, "additional_config", None)
        if isinstance(cfg, Mapping):
            return cfg
    if isinstance(stage0, Mapping):
        for key in ("runtime_config", "engine_args"):
            block = stage0.get(key)
            if isinstance(block, Mapping) and isinstance(block.get("additional_config"), Mapping):
                return block["additional_config"]
        cfg = stage0.get("additional_config")
        if isinstance(cfg, Mapping):
            return cfg
    return {}


def _stage0_max_model_len(engine_client: Any) -> int | None:
    stage_configs = getattr(engine_client, "stage_configs", None) or ()
    if not stage_configs:
        return None
    stage0 = stage_configs[0]
    for owner in (
        getattr(stage0, "model_config", None),
        getattr(stage0, "engine_args", None),
        stage0,
    ):
        val = getattr(owner, "max_model_len", None)
        if isinstance(val, int) and val > 0:
            return int(val)
    if isinstance(stage0, Mapping):
        for key in ("model_config", "engine_args"):
            block = stage0.get(key)
            if isinstance(block, Mapping) and isinstance(block.get("max_model_len"), int):
                return int(block["max_model_len"])
        val = stage0.get("max_model_len")
        if isinstance(val, int) and val > 0:
            return int(val)
    return None


def _stage0_attr(engine_client: Any, attr: str) -> Any:
    stage_configs = getattr(engine_client, "stage_configs", None) or ()
    if not stage_configs:
        return None
    stage0 = stage_configs[0]
    for owner in (
        getattr(stage0, "model_config", None),
        getattr(stage0, "engine_args", None),
        stage0,
    ):
        val = getattr(owner, attr, None)
        if val is not None:
            return val
    if isinstance(stage0, Mapping):
        for key in ("model_config", "engine_args"):
            block = stage0.get(key)
            if isinstance(block, Mapping) and block.get(attr) is not None:
                return block[attr]
        if stage0.get(attr) is not None:
            return stage0[attr]
    return None


def _is_turn_tts_eligible(engine_client: Any, output_modalities: Sequence[str] | None) -> bool:
    if output_modalities is not None and "audio" not in output_modalities:
        return False
    stage_configs = getattr(engine_client, "stage_configs", None) or ()
    if len(stage_configs) < 2:
        return False
    engine = getattr(engine_client, "engine", None)
    pipeline = getattr(engine, "pipeline_config", None)
    if pipeline is not None and getattr(pipeline, "model_type", None) != "minicpmo_5_5_turn":
        return False
    if _stage0_attr(engine_client, "session_mode") == "duplex":
        return False
    model_arch = _stage0_attr(engine_client, "model_arch")
    if model_arch is not None and model_arch != MINICPMO55_ARCH:
        return False
    return True


def _is_verify_enabled(request: Any, engine_client: Any) -> bool:
    stage_enabled = read_bool_flag(
        _stage0_additional_config(engine_client),
        "minicpmo_turn_greedy_verbatim_verify",
        False,
    )
    ctk = getattr(request, "chat_template_kwargs", None)
    if isinstance(ctk, Mapping):
        return read_bool_flag(ctk, "minicpmo_verify_draft", stage_enabled)
    return stage_enabled


def _extract_last_user_text(messages: Any) -> str | None:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        return None
    last = messages[-1]
    role = last.get("role") if isinstance(last, Mapping) else getattr(last, "role", None)
    if role != "user":
        return None
    content = last.get("content") if isinstance(last, Mapping) else getattr(last, "content", None)
    if isinstance(content, str):
        return content if content else None
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, Mapping) or item.get("type") != "text":
                return None
            text = item.get("text")
            if not isinstance(text, str):
                return None
            parts.append(text)
        joined = "".join(parts)
        return joined if joined else None
    return None


def _sampling_supports_greedy_verify(request: Any, sp0: Any) -> bool:
    if sp0 is None or getattr(request, "tools", None) or getattr(request, "echo", False):
        return False
    if getattr(request, "logprobs", False) or getattr(request, "prompt_logprobs", None) is not None:
        return False
    if getattr(sp0, "n", 1) != 1 or getattr(sp0, "temperature", None) != 0.0:
        return False
    if getattr(sp0, "repetition_penalty", 1.0) != 1.0:
        return False
    if getattr(sp0, "presence_penalty", 0.0) != 0.0 or getattr(sp0, "frequency_penalty", 0.0) != 0.0:
        return False
    if getattr(sp0, "min_tokens", 0) != 0 or getattr(sp0, "logit_bias", None):
        return False
    if getattr(sp0, "structured_outputs", None) is not None:
        return False
    if getattr(request, "ignore_eos", False) or getattr(sp0, "ignore_eos", False):
        return False
    if getattr(request, "stop", None) or getattr(sp0, "stop", None):
        return False
    if getattr(sp0, "bad_words", None) or getattr(sp0, "allowed_token_ids", None):
        return False
    if getattr(sp0, "logprobs", None) is not None or getattr(sp0, "prompt_logprobs", None) is not None:
        return False
    return hasattr(sp0, "prompt_logprob_start")


def _verify_greedy_draft(
    res: Any,
    *,
    prefix_len: int,
    draft: Sequence[int],
    stop_ids: set[int],
) -> bool:
    outputs = getattr(res, "outputs", None)
    if not outputs:
        return False
    out = outputs[0]
    gen_ids = list(getattr(out, "token_ids", None) or ())
    if len(gen_ids) != 1 or int(gen_ids[0]) not in stop_ids:
        return False
    prompt_logprobs = getattr(res, "prompt_logprobs", None)
    if not prompt_logprobs or len(prompt_logprobs) < prefix_len + len(draft):
        return False
    for offset, expected_tok in enumerate(draft):
        pos_lp = prompt_logprobs[prefix_len + offset]
        if not isinstance(pos_lp, Mapping) or len(pos_lp) != 1:
            return False
        entry = pos_lp.get(expected_tok)
        if entry is None or getattr(entry, "rank", None) != 1:
            return False
    return True


def _patch_verified_text_output(
    res: Any,
    *,
    prefix: list[int],
    draft: list[int],
    draft_text: str,
) -> Any:
    # Copy before patching: the orchestrator shares the original Stage-0
    # output object with llm2tts on the same event loop.
    patched = copy(res)
    patched.prompt_token_ids = list(prefix)
    patched.prompt_logprobs = None
    out = copy(res.outputs[0])
    stop_tok = int(out.token_ids[0])
    out.token_ids = list(draft) + [stop_tok]
    out.text = draft_text
    out.finish_reason = "stop"
    if getattr(out, "stop_reason", None) is None:
        out.stop_reason = stop_tok
    patched.outputs = [out, *res.outputs[1:]]
    return patched


def maybe_create_turn_greedy_verify_generator(
    *,
    engine_client: Any,
    request: Any,
    tokenizer: Any,
    engine_prompt: Any,
    sampling_params_list: Sequence[Any],
    entry_stage_id: int,
    generate_fn: Callable[[Any, list[Any]], AsyncGenerator[Any, None]],
    output_modalities: Sequence[str] | None = None,
) -> AsyncGenerator[Any, None] | None:
    """Return a verified-greedy-text generator with AR fallback when eligible, else ``None``."""
    if entry_stage_id != 0 or not sampling_params_list or tokenizer is None:
        return None
    if not _is_turn_tts_eligible(engine_client, output_modalities):
        return None
    if not _is_verify_enabled(request, engine_client):
        return None
    if not isinstance(engine_prompt, Mapping):
        return None
    prefix_raw = engine_prompt.get("prompt_token_ids")
    if not prefix_raw or int(prefix_raw[-1]) != TURN_TTS_BOS_ID:
        return None
    sp0 = sampling_params_list[0]
    if not _sampling_supports_greedy_verify(request, sp0):
        return None

    user_text = _extract_last_user_text(getattr(request, "messages", None))
    if not user_text:
        return None

    draft = [int(t) for t in tokenizer.encode(user_text, add_special_tokens=False)]
    max_draft = int(
        _stage0_additional_config(engine_client).get(
            "minicpmo_turn_greedy_verbatim_verify_max_tokens", _DEFAULT_MAX_DRAFT_TOKENS
        )
    )
    if not (1 <= len(draft) <= max_draft):
        return None
    max_tokens = getattr(sp0, "max_tokens", None)
    if max_tokens is not None and len(draft) + 1 > max_tokens:
        return None
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    if any(tok in special_ids or tok >= 248000 for tok in draft):
        return None

    # Keep the broader stop set (Turn TTS stops + caller sampling stops +
    # tokenizer EOS) when checking whether a stop occurs inside the draft,
    # but only accept a terminal hit whose stop token llm2tts can consume
    # via the verified-draft handoff (TURN_TTS_STOP_IDS).
    handoff_stop_ids = set(TURN_TTS_STOP_IDS)
    draft_stop_ids = set(handoff_stop_ids)
    for attr in ("stop_token_ids", "all_stop_token_ids"):
        extra_stops = getattr(sp0, attr, None)
        if extra_stops:
            draft_stop_ids.update(int(t) for t in extra_stops)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        draft_stop_ids.add(eos_id)
    elif isinstance(eos_id, Sequence) and not isinstance(eos_id, (str, bytes)):
        draft_stop_ids.update(int(t) for t in eos_id)
    if any(tok in draft_stop_ids for tok in draft):
        return None

    prefix = [int(t) for t in prefix_raw]
    max_model_len = _stage0_max_model_len(engine_client)
    if max_model_len is not None and len(prefix) + len(draft) + 1 > max_model_len:
        return None

    verify_prompt = dict(engine_prompt)
    verify_prompt["prompt_token_ids"] = prefix + draft
    verify_prompt[MINICPMO55_VERIFIED_DRAFT_START_KEY] = len(prefix)

    verify_sp_list = list(sampling_params_list)
    verify_sp0 = sp0.clone() if hasattr(sp0, "clone") else copy(sp0)
    verify_sp0.max_tokens = 1
    verify_sp0.prompt_logprobs = 1
    verify_sp0.prompt_logprob_start = len(prefix) - 1
    if hasattr(verify_sp0, "flat_logprobs"):
        verify_sp0.flat_logprobs = False
    verify_sp_list[0] = verify_sp0

    draft_text = tokenizer.decode(draft, skip_special_tokens=True)

    async def _verified_stream() -> AsyncGenerator[Any, None]:
        verify_gen = generate_fn(verify_prompt, verify_sp_list)
        verified: bool | None = None
        buffered: list[Any] = []
        try:
            async for item in verify_gen:
                if verified is True:
                    yield item
                    continue
                if getattr(item, "final_output_type", "text") != "text":
                    buffered.append(item)
                    continue
                if not getattr(item, "finished", True) and not getattr(item, "prompt_logprobs", None):
                    continue
                if _verify_greedy_draft(item, prefix_len=len(prefix), draft=draft, stop_ids=handoff_stop_ids):
                    verified = True
                    logger.info_once("MiniCPM-o 5.5 one-pass greedy verbatim verification active (hit).")
                    yield _patch_verified_text_output(item, prefix=prefix, draft=draft, draft_text=draft_text)
                    for pending in buffered:
                        yield pending
                    buffered.clear()
                else:
                    verified = False
                    logger.info(
                        "MiniCPM-o 5.5 greedy verbatim verification missed (draft_len=%d, gen=%s); falling back.",
                        len(draft),
                        list(getattr(item.outputs[0], "token_ids", ()) or ()) if getattr(item, "outputs", None) else [],
                    )
                    break
        finally:
            if verified is False:
                try:
                    await verify_gen.athrow(InternalAttemptCancelled())
                except (StopAsyncIteration, InternalAttemptCancelled):
                    pass
            await verify_gen.aclose()

        if verified is True:
            return

        fallback_gen = generate_fn(engine_prompt, list(sampling_params_list))
        try:
            async for item in fallback_gen:
                yield item
        finally:
            await fallback_gen.aclose()

    return _verified_stream()
