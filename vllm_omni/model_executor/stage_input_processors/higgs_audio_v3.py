# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-input processor for higgs-audio v3: Talker -> Code2Wav.

Two adapters:

* ``talker2code2wav`` is the sync (non-async-chunk) adapter that runs once,
  after Stage 0 has finished, collecting every audio frame into a single
  ``OmniTokensPrompt`` for Stage 1.
* ``talker2code2wav_async_chunk`` is the streaming adapter invoked once per
  emitted talker step. It accumulates raw delay-pattern rows per request and
  flushes a sliding-window chunk to Stage 1 once enough new frames are
  available, holding back ``codec_right_holdback_frames`` trailing frames
  so the codec has future context for the emit region's tail samples. Stage 1
  trims ``left_context_size * hop`` samples off the front and
  ``right_holdback_size * hop`` off the end before emitting PCM.

Key difference from v2: BOC/EOC filtering happens AFTER delay pattern reversal
to avoid corrupting valid tail content.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.data_entry_keys import (
    CodesStruct,
    MetaStruct,
    OmniPayload,
    OmniPayloadStruct,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniTokensPrompt

__all__ = ["talker2code2wav", "talker2code2wav_async_chunk"]

logger = init_logger(__name__)

_NUM_CODEBOOKS = 8
_NUM_REAL_CODES = 1024  # codes in [0, 1023] are real

# Defaults for async_chunk streaming when the deploy YAML connector config
# does not override them. Mirrors the qwen3_tts canonical setting at 25 fps
# codec rate (25 frames = ~1.0 s of audio).
_DEFAULT_CODEC_CHUNK_FRAMES = 25
_DEFAULT_CODEC_LEFT_CONTEXT_FRAMES = 25
_DEFAULT_CODEC_RIGHT_HOLDBACK_FRAMES = 4


def _empty_code2wav_prompt() -> Any:
    return OmniTokensPrompt(
        prompt_token_ids=[],
        multi_modal_data=None,
        mm_processor_kwargs=None,
        additional_information=None,
    )


def _revert_delay_pattern(audio_codes_qt: torch.Tensor) -> torch.Tensor:
    """Reverse the MusicGen-style delay pattern.

    Input shape: [num_codebooks, seq_len + num_codebooks - 1].
    Output shape: [num_codebooks, seq_len].

    For each codebook i, extract delayed[i, i : i + seq_len] to remove
    the i leading BOC pads and Q-1-i trailing EOC entries.
    """
    if audio_codes_qt.ndim != 2:
        raise ValueError(f"_revert_delay_pattern expects [Q, T] input; got {tuple(audio_codes_qt.shape)}")
    q, t = audio_codes_qt.shape
    if q != _NUM_CODEBOOKS:
        raise ValueError(f"Expected exactly {_NUM_CODEBOOKS} codebook rows, got {q}. Input shape: [{q}, {t}]")
    if t < q:
        raise ValueError(f"Not enough frames to revert delay pattern: T={t} < Q={q}")
    seq_len = t - q + 1
    out_l = []
    for i in range(q):
        out_l.append(audio_codes_qt[i : i + 1, i : seq_len + i])
    return torch.cat(out_l, dim=0)


def _valid_code_prefix(audio_codes_qt: torch.Tensor) -> torch.Tensor:
    """Keep complete codec frames preceding the first stream special/pad.

    Called after de-delay. A mixed frame containing EOC in just one codebook
    is not decodable audio. Replacing that EOC with code 0 creates a valid but
    unrelated codec vector, which can produce a sentence-tail noise burst.
    Keep a prefix rather than compacting frames so streaming offsets remain
    in the original de-delayed frame coordinates.
    """
    invalid = ((audio_codes_qt < 0) | (audio_codes_qt >= _NUM_REAL_CODES)).any(dim=0)
    positions = invalid.nonzero(as_tuple=True)[0]
    if positions.numel():
        return audio_codes_qt[:, : int(positions[0])]
    return audio_codes_qt


def _whole_utterance_codec_codes(audio_rows: torch.Tensor) -> torch.Tensor:
    """Convert complete delayed [T, Q] rows to flat codebook-major CPU codes."""
    codes = _revert_delay_pattern(audio_rows.to(device="cpu", dtype=torch.long).t().contiguous())
    # EOC ramp-down can leave more than one incomplete frame. Do not
    # synthesize replacement codes or drop a valid final frame blindly.
    codes = _valid_code_prefix(codes)
    return codes.reshape(-1).contiguous()


def talker2code2wav(
    source_outputs: list[Any],
    prompt: Any = None,
    _requires_multimodal_data: bool = False,
) -> list[Any]:
    """Sync: collect all talker codes, revert delay pattern, filter, pass to code2wav."""

    code2wav_inputs: list[Any] = []
    for talker_output in source_outputs:
        if not talker_output.finished:
            continue
        output = talker_output.outputs[0]
        mm = output.multimodal_output
        mm_codes = mm.get("codes", {})

        audio_codes = mm_codes.get("audio")
        if audio_codes is None or not isinstance(audio_codes, torch.Tensor) or audio_codes.numel() == 0:
            code2wav_inputs.append(_empty_code2wav_prompt())
            continue

        audio_codes = audio_codes.to(torch.long)
        if audio_codes.ndim == 1:
            if audio_codes.numel() % _NUM_CODEBOOKS != 0:
                raise ValueError(
                    f"flat audio_codes length {audio_codes.numel()} not divisible by num_codebooks={_NUM_CODEBOOKS}"
                )
            audio_codes = audio_codes.reshape(-1, _NUM_CODEBOOKS)

        if audio_codes.ndim != 2:
            raise ValueError(f"audio_codes must be 1D or 2D; got shape {tuple(audio_codes.shape)}")

        # Validate codebook count
        if audio_codes.shape[1] != _NUM_CODEBOOKS:
            raise ValueError(
                f"Expected {_NUM_CODEBOOKS} codebooks per frame, "
                f"got {audio_codes.shape[1]}. Audio codes shape: {tuple(audio_codes.shape)}"
            )

        try:
            codec_codes = _whole_utterance_codec_codes(audio_codes)
        except ValueError as exc:
            logger.warning("Skipping invalid Higgs Audio v3 code sequence for Stage 1: %s", exc)
            code2wav_inputs.append(_empty_code2wav_prompt())
            continue

        code2wav_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=codec_codes.tolist(),
                multi_modal_data=None,
                mm_processor_kwargs=None,
                additional_information=None,
            )
        )
    return code2wav_inputs


# ---------------------------------------------------------------------------
# Async-chunk streaming adapter (sliding window + holdback).
# ---------------------------------------------------------------------------


def _extract_step_rows(pooling_output: OmniPayload) -> list[list[int]]:
    codes = pooling_output.get("codes")
    audio = codes.get("audio") if isinstance(codes, dict) else None
    if not isinstance(audio, torch.Tensor) or not audio.numel():
        return []
    if audio.ndim not in (1, 2) or audio.shape[-1] != _NUM_CODEBOOKS:
        raise ValueError(f"unexpected audio_codes shape for higgs_audio_v3 async_chunk: {tuple(audio.shape)}")
    if audio.device.type != "cpu" or audio.is_floating_point():
        audio = audio.to(device="cpu", dtype=torch.long)
    return [audio.tolist()] if audio.ndim == 1 else audio.tolist()


def _append_step_rows(transfer_manager, request_id, rows, finished, config, emitted_frames):
    buffered = transfer_manager.code_prompt_token_ids[request_id]
    chunks = []
    # Flush at the same row as in single-step decode, including when the
    # last row of this batch also triggers the terminal flush.
    for row in rows[:-1]:
        buffered.append(row)
        chunk = _flush_async_chunk(transfer_manager, request_id, False, config, emitted_frames)
        if chunk is not None:
            chunks.append(chunk)
    if rows:
        buffered.append(rows[-1])
    chunk = _flush_async_chunk(transfer_manager, request_id, finished, config, emitted_frames)
    if not chunks:
        return chunk
    if chunk is not None:
        chunks.append(chunk)
    return chunks[0] if len(chunks) == 1 else tuple(chunks)


def talker2code2wav_async_chunk(
    transfer_manager: Any,
    multimodal_output: OmniPayload | None,
    request: Any,
    is_finished: bool = False,
) -> OmniPayloadStruct | tuple[OmniPayloadStruct, ...] | None:
    """Streaming adapter: per-step accumulator + sliding-window de-delay flush.

    Algorithm:

    * Append each step's raw delay-pattern row to a per-request buffer.
    * Track ``emitted_frames``: how many de-delayed frames' worth of audio
      Stage 1 has already emitted for this request.
    * With ``N`` accumulated rows we can recover ``N - Q + 1`` de-delayed
      frames (the de-delay drops Q-1 leading BOC pads).
    * Hold back the trailing ``H = codec_right_holdback_frames`` de-delayed
      frames so the codec has future context for the emit region's last
      samples. The emit boundary therefore lives at
      ``target_emit = max(0, de_delayed_total - H)`` for non-final calls
      and ``de_delayed_total`` for the final flush.
    * When ``target_emit - emitted_frames >= chunk_size`` (or the request
      finishes), build a sliding window spanning
      ``[emitted_frames - L, target_emit + H]`` de-delayed frames; that
      corresponds to AR rows
      ``[emitted_frames - L, target_emit + H + Q - 1]``. Apply de-delay,
      retain only the complete real-code prefix, and emit codebook-major
      flat. Exclude invalid frames from both audio and right context.
    * Stage 1 trims the actual left context and right holdback recorded in
      the payload metadata. Invalid tail frames can reduce the right context
      and new audio below the configured window sizes. Net new audio per
      call is ``actual_chunk * hop_length`` samples.
    """
    request_id = request.external_req_id
    finished = bool(is_finished or request.is_finished())
    pooling_output = multimodal_output

    # Per-request rolling state. ``code_prompt_token_ids`` is the
    # framework-provided buffer; ``higgs_v3_emitted_frames`` tracks how many
    # de-delayed frames we have already flushed for this request.
    get_state = getattr(transfer_manager, "get_processor_request_state", None)
    if callable(get_state):
        emitted_frames = get_state("higgs_v3_emitted_frames")
    else:
        emitted_frames = getattr(transfer_manager, "higgs_v3_emitted_frames", None)
        if emitted_frames is None:
            emitted_frames = {}
            transfer_manager.higgs_v3_emitted_frames = emitted_frames

    if not isinstance(pooling_output, dict) and not finished:
        return None
    rows = _extract_step_rows(pooling_output) if isinstance(pooling_output, dict) else []
    return _append_step_rows(
        transfer_manager, request_id, rows, finished, _async_chunk_config(transfer_manager), emitted_frames
    )


def _async_chunk_config(transfer_manager: Any) -> tuple[int, int, int, int]:
    connector = getattr(transfer_manager, "connector", None)
    return parse_async_chunk_config(getattr(connector, "config", {}) or {})


def parse_async_chunk_config(raw_cfg: dict[str, Any]) -> tuple[int, int, int, int]:
    """Validated (chunk, left context, right holdback, initial chunk) frames."""
    cfg = raw_cfg.get("extra", raw_cfg) if isinstance(raw_cfg, dict) else {}
    chunk_size = int(cfg.get("codec_chunk_frames", _DEFAULT_CODEC_CHUNK_FRAMES))
    left_context_size_config = int(cfg.get("codec_left_context_frames", _DEFAULT_CODEC_LEFT_CONTEXT_FRAMES))
    right_holdback_size_config = int(cfg.get("codec_right_holdback_frames", _DEFAULT_CODEC_RIGHT_HOLDBACK_FRAMES))
    configured_initial_chunk_size = int(cfg.get("initial_codec_chunk_frames") or 0)

    if (
        chunk_size <= 0
        or left_context_size_config < 0
        or right_holdback_size_config < 0
        or configured_initial_chunk_size < 0
    ):
        raise ValueError(
            f"Invalid codec chunk config: codec_chunk_frames={chunk_size}, "
            f"codec_left_context_frames={left_context_size_config}, "
            f"codec_right_holdback_frames={right_holdback_size_config}, "
            f"initial_codec_chunk_frames={configured_initial_chunk_size}"
        )
    return chunk_size, left_context_size_config, right_holdback_size_config, configured_initial_chunk_size


def _flush_async_chunk(
    transfer_manager: Any,
    request_id: str,
    finished: bool,
    config: tuple[int, int, int, int],
    emitted_frames: dict[str, int],
) -> OmniPayloadStruct | None:
    """Emit the next sliding-window codec chunk once enough rows accumulated."""
    chunk_size, left_context_size_config, right_holdback_size_config, configured_initial_chunk_size = config
    n_rows = len(transfer_manager.code_prompt_token_ids[request_id])
    de_delayed_total = max(0, n_rows - (_NUM_CODEBOOKS - 1))
    emitted = int(emitted_frames.get(request_id, 0))

    # Hold back the trailing H frames from the emit boundary unless the
    # request is finishing - the final chunk needs no future context.
    H = 0 if finished else right_holdback_size_config
    target_emit = max(0, de_delayed_total - H)
    pending = target_emit - emitted

    # First-chunk fast path for TTFA.
    if emitted == 0 and 0 < configured_initial_chunk_size < chunk_size:
        target_chunk = configured_initial_chunk_size
    else:
        target_chunk = chunk_size

    if not finished and pending < target_chunk:
        return None

    if pending <= 0:
        if finished:
            emitted_frames.pop(request_id, None)
            return OmniPayloadStruct(
                codes=CodesStruct(audio=torch.empty(0, dtype=torch.long)),
                meta=MetaStruct(finished=torch.tensor(True, dtype=torch.bool)),
            )
        return None

    desired_left_context = min(left_context_size_config, emitted)

    # Window in AR-row space: span the de-delayed frames
    # [emitted - L, target_emit + H) which require AR rows
    # [emitted - L, target_emit + H + Q - 1).
    window_row_start = emitted - desired_left_context
    window_row_end_exclusive = target_emit + H + (_NUM_CODEBOOKS - 1)
    if window_row_end_exclusive > n_rows:
        # Defensive: pending >= 0 was checked above; this should be unreachable
        # for non-final calls. On the final call we cap to n_rows.
        if not finished:
            return None
        window_row_end_exclusive = n_rows

    window_rows = transfer_manager.code_prompt_token_ids[request_id][window_row_start:window_row_end_exclusive]
    if len(window_rows) < _NUM_CODEBOOKS:
        if finished:
            emitted_frames.pop(request_id, None)
            return OmniPayloadStruct(
                codes=CodesStruct(audio=torch.empty(0, dtype=torch.long)),
                meta=MetaStruct(finished=torch.tensor(True, dtype=torch.bool)),
            )
        return None

    codes_qt = torch.tensor(window_rows, dtype=torch.long).t().contiguous()
    try:
        de_delayed = _revert_delay_pattern(codes_qt)
    except ValueError:
        logger.warning(
            "async_chunk: insufficient frames for delay pattern reversal "
            "(T=%d < Q=%d, request=%s). Returning empty chunk.",
            codes_qt.shape[1],
            codes_qt.shape[0],
            request_id,
        )
        emitted_frames.pop(request_id, None)
        return OmniPayloadStruct(
            codes=CodesStruct(audio=torch.empty(0, dtype=torch.long)),
            meta=MetaStruct(finished=torch.tensor(True, dtype=torch.bool)),
        )
    # Never let ramp-down specials reach the codec, even as right context
    # on a non-final chunk. The finish notification can follow the EOC rows.
    de_delayed = _valid_code_prefix(de_delayed)
    actual_chunk = min(pending, max(0, de_delayed.shape[-1] - desired_left_context))
    if actual_chunk == 0:
        if finished:
            emitted_frames.pop(request_id, None)
            return OmniPayloadStruct(
                codes=CodesStruct(audio=torch.empty(0, dtype=torch.long)),
                meta=MetaStruct(finished=torch.tensor(True, dtype=torch.bool)),
            )
        return None

    codec_codes = de_delayed.reshape(-1)
    left_context_emitted = desired_left_context
    right_holdback_emitted = de_delayed.shape[-1] - desired_left_context - actual_chunk

    emitted_frames[request_id] = emitted + actual_chunk
    if finished:
        emitted_frames.pop(request_id, None)

    meta = MetaStruct(
        left_context_size=left_context_emitted,
        right_holdback_size=right_holdback_emitted,
        finished=torch.tensor(finished, dtype=torch.bool),
    )
    return OmniPayloadStruct(
        codes=CodesStruct(audio=codec_codes),
        meta=meta,
    )


def talker2code2wav_async_chunk_batch(
    transfer_manager: Any,
    pooling_outputs: list[OmniPayload | None],
    requests: list[Any],
    is_finished: list[bool],
) -> list[OmniPayloadStruct | tuple[OmniPayloadStruct, ...] | OmniClientError | None]:
    """Build streaming chunks with one host conversion per request."""
    if not (len(pooling_outputs) == len(requests) == len(is_finished)):
        raise ValueError("batch codec inputs must have identical lengths")
    get_state = getattr(transfer_manager, "get_processor_request_state", None)
    if callable(get_state):
        emitted_frames = get_state("higgs_v3_emitted_frames")
    else:
        emitted_frames = getattr(transfer_manager, "higgs_v3_emitted_frames", None)
        if emitted_frames is None:
            emitted_frames = {}
            transfer_manager.higgs_v3_emitted_frames = emitted_frames
    config = None
    payloads: list[OmniPayloadStruct | tuple[OmniPayloadStruct, ...] | OmniClientError | None] = []
    for pooling_output, request, finished_flag in zip(pooling_outputs, requests, is_finished, strict=True):
        request_id = request.external_req_id
        finished = bool(finished_flag or request.is_finished())
        if not isinstance(pooling_output, dict) and not finished:
            payloads.append(None)
            continue
        if config is None:
            config = _async_chunk_config(transfer_manager)
        try:
            rows = _extract_step_rows(pooling_output) if isinstance(pooling_output, dict) else []
            payloads.append(_append_step_rows(transfer_manager, request_id, rows, finished, config, emitted_frames))
        except OmniClientError as exc:
            payloads.append(exc)
    return payloads


def talker2code2wav_token_only(source_outputs, prompt=None, _requires_multimodal_data=False):
    """Control slots for the native full-payload consumer."""
    result = []
    for output in source_outputs:
        if not output.finished:
            continue
        mm = getattr(output.outputs[0], "multimodal_output", None)
        if isinstance(mm, Mapping) and isinstance(mm.get("codes", {}).get("audio"), torch.Tensor):
            result.extend(talker2code2wav([output], prompt, _requires_multimodal_data))
        else:
            result.append(OmniTokensPrompt(prompt_token_ids=[0]))
    return result


def talker2code2wav_full_payload(transfer_manager, pooling_output, request):
    """De-delay the accumulated raw rows once before native codec delivery."""
    del transfer_manager, request
    audio = pooling_output.get("codes.audio") if isinstance(pooling_output, dict) else None
    if audio is None and isinstance(pooling_output, dict):
        audio = pooling_output.get("codes", {}).get("audio")
    codes = torch.empty(0, dtype=torch.long)
    if isinstance(audio, torch.Tensor) and audio.numel():
        if audio.numel() % _NUM_CODEBOOKS:
            raise ValueError("Higgs payload must contain complete codebook rows")
        rows = audio.reshape(-1, _NUM_CODEBOOKS).to(device="cpu", dtype=torch.long)
        if rows.shape[0] >= _NUM_CODEBOOKS:
            codes = _whole_utterance_codec_codes(rows)
    return {"codes": {"audio": codes}, "meta": {"finished": torch.tensor(True)}}
