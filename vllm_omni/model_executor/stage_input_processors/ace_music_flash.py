# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-input processors for ACE-Music-V1-Flash: Looped AR LM -> Acoustic (DiT + SpecDecoder)."""

from __future__ import annotations

from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.data_entry_keys import CodesStruct, MetaStruct, OmniPayloadStruct
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.inputs.data import OmniTokensPrompt
from vllm_omni.model_executor.models.ace_music_flash.constants import (
    MUSIC_TOKEN_END,
    MUSIC_TOKEN_START,
)
from vllm_omni.model_executor.models.ace_music_flash.timeline import CONTEXT, HOP

logger = init_logger(__name__)

_STATE_KEY = "_ace_music_flash_async_state"


def _music_id_range(request: Any) -> tuple[int, int]:
    """Read (first, last) music token IDs from request extra_args or checkpoint constants."""
    extra = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
    if "ace_music_token_start" in extra and "ace_music_token_end" in extra:
        return int(extra["ace_music_token_start"]), int(extra["ace_music_token_end"])
    return int(MUSIC_TOKEN_START), int(MUSIC_TOKEN_END)


def _extract_raw_music_codes(token_ids: list[int], first: int, last: int) -> list[int]:
    return [tok - first for tok in token_ids if first <= tok <= last]


def _extract_condition_json(request: Any) -> str | None:
    add_info = getattr(request, "additional_information", None)
    if add_info is None:
        return None
    if not isinstance(add_info, dict):
        add_info = deserialize_additional_information(add_info)
    if not isinstance(add_info, dict):
        return None
    val = add_info.get("ace_condition_json")
    if isinstance(val, (list, tuple)) and val:
        val = val[0]
    return val if isinstance(val, str) and val else None


def _forwarder_state(transfer_manager: Any, request_id: str) -> dict[str, Any]:
    req_state = transfer_manager.request_payload.get(request_id)
    if not isinstance(req_state, dict) or _STATE_KEY not in req_state:
        req_state = {
            _STATE_KEY: {
                "chunk_seq": 0,
                "sent_frames": 0,
                "next_trigger": CONTEXT,
                "terminal_sent": False,
                "seen_tokens": 0,
                "pending_codes": [],
                "last_code": None,
            }
        }
        transfer_manager.request_payload[request_id] = req_state
    return req_state[_STATE_KEY]


def ar2acoustic_async_chunk(
    transfer_manager: Any,
    multimodal_output: dict[str, Any] | None,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Stream music-token windows from Stage 0 (Looped LM) to Stage 1 (DiT + SpecDecoder).

    Emits delta music-token spans when the acoustic stage can render a window
    (at 256 frames, then every 512 frames), plus a final flush on EOS.
    """
    del multimodal_output
    extra = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
    if extra.get("ace_stage") in ("plan", "abc"):
        return None

    request_id = request.external_req_id
    finished = bool(is_finished or request.is_finished())
    state = _forwarder_state(transfer_manager, request_id)
    if state["terminal_sent"]:
        return None

    first, last = _music_id_range(request)
    sampled_ids = getattr(request, "sampled_token_ids", None)
    if sampled_ids is None:
        output_ids = getattr(request, "output_token_ids", None) or ()
        sampled_ids = output_ids[state["seen_tokens"] :]
        state["seen_tokens"] = len(output_ids)
    delta_codes = state["pending_codes"]
    delta_codes.extend(_extract_raw_music_codes(sampled_ids, first, last))
    sent_frames = int(state["sent_frames"])
    total_frames = sent_frames + len(delta_codes)

    should_emit = finished or (total_frames >= int(state["next_trigger"]))
    if not should_emit:
        return None

    chunk_seq = int(state["chunk_seq"])
    state["chunk_seq"] = chunk_seq + 1
    state["sent_frames"] = total_frames
    state["pending_codes"] = []
    if delta_codes:
        state["last_code"] = delta_codes[-1]
    if not finished:
        while total_frames >= int(state["next_trigger"]):
            state["next_trigger"] = int(state["next_trigger"]) + HOP
    else:
        state["terminal_sent"] = True

    seed = getattr(getattr(request, "sampling_params", None), "seed", None)
    cond_json = _extract_condition_json(request) if chunk_seq == 0 else None

    num_processed = sent_frames
    payload_codes = delta_codes
    if not payload_codes and finished and total_frames > 0:
        # Repeat the last already-sent code with span_start=total_frames-1 so Stage 1's
        # scheduler still schedules a final forward() pass to flush Timeline.pending/tail;
        # acoustic.py deduplicates via num_processed_tokens without appending duplicates.
        payload_codes = [state["last_code"]]
        num_processed = total_frames - 1

    finished_flag = torch.tensor(finished, dtype=torch.bool)
    meta = MetaStruct(
        chunk_seq=chunk_seq,
        num_processed_tokens=num_processed,
        codec_chunk_frames=len(delta_codes),
        last_chunk=finished,
        stream_finished=finished_flag,
        finished=finished_flag,
        req_id=[request_id],
        audio_seed=int(seed) if isinstance(seed, int) else 42,
        ace_condition_json=cond_json,
    )
    if not payload_codes:
        return OmniPayloadStruct(meta=meta)

    codes_tensor = torch.tensor(payload_codes, dtype=torch.long).unsqueeze(1)
    return OmniPayloadStruct(codes=CodesStruct(audio=codes_tensor), meta=meta)


ar2acoustic_async_chunk._requires_sampled_token_ids = True  # type: ignore[attr-defined]


def ar2acoustic(
    source_outputs: list[Any],
    prompt: Any = None,
    _requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Non-streaming Stage 0 -> Stage 1 handoff when ``async_chunk: false``."""
    del prompt, _requires_multimodal_data
    acoustic_inputs: list[OmniTokensPrompt] = []
    for ar_output in source_outputs:
        if not ar_output.finished:
            continue
        output = ar_output.outputs[0]
        first, last = _music_id_range(ar_output)
        raw_codes = _extract_raw_music_codes(list(output.token_ids), first, last)
        total_frames = len(raw_codes)
        cond_json = _extract_condition_json(ar_output)
        seed = getattr(getattr(ar_output, "sampling_params", None), "seed", None)

        meta: dict[str, Any] = {
            "chunk_seq": 0,
            "num_processed_tokens": 0,
            "codec_chunk_frames": total_frames,
            "last_chunk": True,
            "stream_finished": torch.tensor(True, dtype=torch.bool),
            "req_id": [ar_output.request_id],
            "audio_seed": int(seed) if isinstance(seed, int) else 42,
        }
        if cond_json is not None:
            meta["ace_condition_json"] = cond_json

        additional_information: dict[str, Any] = {"meta": meta}
        if raw_codes:
            additional_information["codes"] = {
                "audio": torch.tensor(raw_codes, dtype=torch.long).unsqueeze(1),
            }
        num_windows = max(1, -(-total_frames // HOP)) if total_frames else 1
        acoustic_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[0] * num_windows,
                multi_modal_data=None,
                mm_processor_kwargs=None,
                additional_information=additional_information,
            )
        )
    return acoustic_inputs


__all__ = ["ar2acoustic", "ar2acoustic_async_chunk"]
