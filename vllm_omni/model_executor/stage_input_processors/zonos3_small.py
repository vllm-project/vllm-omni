# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-0 -> Stage-1 async-chunk input processor for Zonos3-Small."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from vllm_omni.data_entry_keys import CodesStruct, MetaStruct, OmniPayloadStruct
from vllm_omni.model_executor.models.zonos3_small.constants import NUM_CODEBOOKS

DEFAULT_CODEC_CHUNK_RAMP: tuple[int, ...] = (2, 2, 4, 8)
DEFAULT_CODEC_CHUNK_FRAMES: int = 16
_STATE_KEY = "_zonos3_stream"


def _chunk_config(transfer_manager: object) -> tuple[tuple[int, ...], int]:
    connector = getattr(transfer_manager, "connector", None)
    raw = getattr(connector, "config", None) or {}
    cfg = raw.get("extra", raw) if isinstance(raw, Mapping) else {}
    if not isinstance(cfg, Mapping):
        cfg = {}
    ramp_raw = cfg.get("codec_chunk_ramp", DEFAULT_CODEC_CHUNK_RAMP)
    if isinstance(ramp_raw, str):
        ramp = tuple(int(x.strip()) for x in ramp_raw.split(",") if x.strip())
    elif isinstance(ramp_raw, (list, tuple)):
        ramp = tuple(int(x) for x in ramp_raw)
    else:
        ramp = DEFAULT_CODEC_CHUNK_RAMP
    steady_frames = int(cfg.get("codec_chunk_frames", DEFAULT_CODEC_CHUNK_FRAMES))
    return ramp, steady_frames


def _extract_audio_frames(multimodal_output: Mapping[str, object] | None) -> torch.Tensor | None:
    if not isinstance(multimodal_output, Mapping):
        return None
    codes_obj = multimodal_output.get("codes")
    audio_obj = codes_obj.get("audio") if isinstance(codes_obj, Mapping) else None
    if audio_obj is None:
        audio_obj = multimodal_output.get("codes.audio")
    if not isinstance(audio_obj, torch.Tensor) or audio_obj.numel() == 0:
        return None
    return audio_obj


def zonos3_to_codec_async_chunk(
    transfer_manager: object,
    multimodal_output: dict[str, object] | None,
    request: object,
    is_finished: bool = False,
) -> OmniPayloadStruct | None:
    """Accumulate un-sheared ``[F, 10]`` codec frames and emit ramped ``OmniPayloadStruct`` chunks.

    For text-only requests (ASR, translation, chat, captioning, completions), no audio frames
    arrive and a terminal ``skip_generation=True`` marker is emitted on finish so Stage 1 skips decoding.
    """
    req_id = str(getattr(request, "external_req_id", None) or getattr(request, "request_id", id(request)))
    finished = bool(is_finished or (hasattr(request, "is_finished") and request.is_finished()))
    ramp, steady_frames = _chunk_config(transfer_manager)

    request_payload = getattr(transfer_manager, "request_payload", None)
    if not isinstance(request_payload, dict):
        request_payload = {}
        setattr(transfer_manager, "request_payload", request_payload)
    state: dict[str, object] = request_payload.setdefault(req_id, {}).setdefault(
        _STATE_KEY,
        {"pending": [], "windows": 0},
    )
    pending_obj = state["pending"]
    assert isinstance(pending_obj, list)
    pending: list[torch.Tensor] = pending_obj
    emitted_idx = int(state["windows"]) if isinstance(state["windows"], int) else 0

    new_frames = _extract_audio_frames(multimodal_output)
    if new_frames is not None:
        if new_frames.ndim == 1:
            new_frames = new_frames.reshape(-1, NUM_CODEBOOKS)
        valid_frames = new_frames[new_frames[:, 0] >= 0]
        if valid_frames.shape[0] > 0:
            pending.append(valid_frames.detach().to(torch.int16).cpu())

    total_frames = sum(int(t.shape[0]) for t in pending)
    target = ramp[emitted_idx] if emitted_idx < len(ramp) else steady_frames

    if total_frames == 0 and emitted_idx == 0:
        if finished:
            request_payload.pop(req_id, None)
            return OmniPayloadStruct(
                meta=MetaStruct(
                    finished=torch.tensor(True, dtype=torch.bool),
                    skip_generation=True,
                )
            )
        return None

    if not finished and total_frames < target:
        return None

    all_codes = torch.cat(pending, dim=0) if pending else torch.empty((0, NUM_CODEBOOKS), dtype=torch.int16)
    if finished:
        emit_codes = all_codes
        pending.clear()
        request_payload.pop(req_id, None)
    else:
        emit_codes = all_codes[:target]
        rem = all_codes[target:]
        pending.clear()
        if rem.shape[0] > 0:
            pending.append(rem)
        state["windows"] = emitted_idx + 1

    return OmniPayloadStruct(
        codes=CodesStruct(audio=emit_codes),
        meta=MetaStruct(finished=torch.tensor(finished, dtype=torch.bool), request_id=req_id),
    )
