# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 ids for the opt-in per-unit token trace (``extra_body.trace_tokens``).

``unit_token_trace`` reports what the Thinker (Stage 0) and the Talker (Stage 1)
consumed and produced for one unit; the plugin's hook of the same name calls it.

The Talker's per-unit input is built by the Thinker->Talker stage bridge
(``llm2tts``, which runs in the orchestrator process): the unit's Thinker text
ids, embedded and summed with their projected hidden states, then the
boundary the Talker appends (``_build_condition_embeddings``): ``<audio_bos>``
alone for a streaming condition, ``<text_eos><audio_bos>`` for an empty
condition and for the turn-end condition of a turn whose text ends a
sentence. The scheduler only sees placeholder ids for that prompt, so the
bridge records the real ids here for traced sessions, boundary included, and
the plugin's ``unit_token_trace`` takes one entry per Talker segment end.

The Talker's output is not its completion's ``token_ids`` either: with the
K-step Talker (the default CUDA and NPU deploys) those are the stop head's
control ids (continue/stop), and the codec frames are sampled in-model. In
the default deploy (``async_chunk``) they travel worker to worker, through the
connector, to Code2Wav: the Talker's outputs reach the orchestrator once per
segment, without them, and the device-side Talker never reads them to its
host either. Code2Wav therefore echoes the frames each of its chunks decodes
(``meta.codec_ids``, the producer's left context excluded), and the plugin
reports them as the Code2Wav stage's input for the unit the chunk is credited
to (``code2wav_codec_ids``). The echo is confined to traced sessions, and the
mark travels with the request: the Thinker->Talker bridge (``llm2tts``) runs
where this module's traced-session set lives and stamps ``trace_tokens`` on the
hand-off metadata of a traced session's Talker request (``is_traced``,
``TRACE_TOKENS_KEY``); the Talker->Code2Wav bridge runs in the Talker's engine
process, reads the stamp from the request and carries it onto every chunk
payload it builds; Code2Wav copies and publishes the ids for stamped chunks
alone. An untraced session's chunks carry no such key and cost nothing.
Where the Talker's outputs do carry ``codes.audio`` to the orchestrator (an
orchestrator-fed Talker->Code2Wav bridge), the plugin also collects them per
Talker output (``talker_step_codes``, via the engine's ``unit_token_trace_step``,
with ``meta.codec_frame_valid`` where present) and reports them as the Talker's
output; the completion ids are never reported.

Entries are keyed by the stage request id, which carries the session and the
epoch: a cancelled epoch's leftover hand-offs are dropped when the next epoch's
request records its first one, and everything of a session goes when its trace
stops. With no traced session the bridge does nothing beyond one set check.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

from vllm_omni.engine.duplex.contracts import duplex_session_id_from_request_id
from vllm_omni.engine.duplex.plugin import token_id_list
from vllm_omni.model_executor.common.request_outputs import first_completion, multimodal_output
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_prompt_snapshot import unpack_duplex_prompt_ids

#: ``tts_config.audio_bos_token_id`` of the released checkpoint; the Talker
#: appends it after the hand-off condition (``_build_condition_embeddings``).
TTS_AUDIO_BOS_ID = 151687
#: ``tts_config.text_eos_token_id``: precedes ``<audio_bos>`` when the condition closes the text.
TTS_TEXT_EOS_ID = 151692

#: Hand-off metadata key (``meta.trace_tokens``) marking a traced session's Talker request and its Code2Wav chunks.
TRACE_TOKENS_KEY = "trace_tokens"

_TRACED_SESSIONS: set[str] = set()
#: session id -> (text_eos id, audio_bos id) its Talker appends: the checkpoint's, passed by the plugin (``start``)
_BOUNDARIES: dict[str, tuple[int, int]] = {}
#: request id -> (session id, Talker inputs (hand-off ids + boundary) not yet taken by a Talker segment end)
_HANDOFFS: dict[str, tuple[str, deque[list[object]]]] = {}


def talker_boundary_ids(tts_config: object | None) -> tuple[int, int]:
    """``(text_eos id, audio_bos id)`` the Talker appends, read as the Talker reads them: the
    checkpoint's ``tts_config`` where it names them, the released checkpoint's ids otherwise."""
    return (
        int(getattr(tts_config, "text_eos_token_id", TTS_TEXT_EOS_ID)),
        int(getattr(tts_config, "audio_bos_token_id", TTS_AUDIO_BOS_ID)),
    )


def start(session_id: str, *, boundary_ids: tuple[int, int] = (TTS_TEXT_EOS_ID, TTS_AUDIO_BOS_ID)) -> None:
    _TRACED_SESSIONS.add(session_id)
    _BOUNDARIES[session_id] = (int(boundary_ids[0]), int(boundary_ids[1]))


def stop(session_id: str) -> None:
    _TRACED_SESSIONS.discard(session_id)
    _BOUNDARIES.pop(session_id, None)
    for request_id in [rid for rid, (sid, _) in _HANDOFFS.items() if sid == session_id]:
        del _HANDOFFS[request_id]


def traced_session(request_id: str) -> str | None:
    """The traced session a stage request belongs to, or ``None``; one set check when nothing is traced."""
    if not _TRACED_SESSIONS:
        return None
    session_id = duplex_session_id_from_request_id(request_id)
    return session_id if session_id is not None and session_id in _TRACED_SESSIONS else None


def is_traced(request_id: str) -> bool:
    """Whether a stage request belongs to a traced session (its Talker hand-offs are stamped ``trace_tokens``)."""
    return traced_session(request_id) is not None


def record_handoff(request_id: str, token_ids: list[int], *, closes_text: bool) -> None:
    """Called by the stage bridge for every Talker hand-off; a no-op unless the session is traced.

    ``closes_text`` is whether the Talker ends this condition with
    ``<text_eos><audio_bos>`` (the bridge reserves two boundary slots: an empty
    hand-off, or a turn end whose text ends a sentence) rather than
    ``<audio_bos>`` alone. The Talker's boundary ids (the session's, see
    ``start``) are labelled explicitly: the Thinker tokenizer names the same
    ids differently.
    """
    session_id = traced_session(request_id)
    if session_id is None:
        return
    entry = _HANDOFFS.get(request_id)
    if entry is None:
        # A new request of this session (a new epoch): an older one's hand-offs never reach a Talker.
        for stale in [rid for rid, (sid, _) in _HANDOFFS.items() if sid == session_id]:
            del _HANDOFFS[stale]
        entry = _HANDOFFS[request_id] = (session_id, deque())
    text_eos_id, audio_bos_id = _BOUNDARIES.get(session_id, (TTS_TEXT_EOS_ID, TTS_AUDIO_BOS_ID))
    talker_input: list[object] = [int(token_id) for token_id in token_ids]
    if closes_text:
        talker_input.append([text_eos_id, "<text_eos>"])
    talker_input.append([audio_bos_id, "<audio_bos>"])
    entry[1].append(talker_input)


def pop_handoff(request_id: str) -> list[object] | None:
    entry = _HANDOFFS.get(request_id)
    return entry[1].popleft() if entry is not None and entry[1] else None


def code2wav_codec_ids(output: object) -> list[int]:
    """The codec frames one Code2Wav output decoded (``meta.codec_ids``, left context excluded)."""
    payload = multimodal_output(output, first_completion(output))
    value = payload.get("meta.codec_ids")
    if value is None:
        meta = payload.get("meta")
        value = meta.get("codec_ids") if isinstance(meta, Mapping) else None
    if isinstance(value, list | tuple) and value and not isinstance(value[0], int):
        # Per-request lists of the generation runner's wire payload: this output's row is the last.
        value = value[-1]
    return token_id_list(value)


def talker_step_codes(output: object) -> list[int] | None:
    """The codec frames one Talker output handed to Code2Wav (``unit_token_trace_step`` for Stage 1), or None.

    Read as the Code2Wav bridge reads them: ``codes.audio`` of the output's
    multimodal payload, masked by ``meta.codec_frame_valid`` where the
    device-side path publishes one. An output without codec payload (a
    prefill, a control-only step) yields None. The sampled codec EOS is not a
    frame handed on and is not reported.
    """
    # Imported here: the bridge module imports this one.
    from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import _extract_codec_delta

    payload = multimodal_output(output, first_completion(output))
    if "codes" not in payload and "codes.audio" not in payload:
        return None
    codes = _extract_codec_delta(payload, str(getattr(output, "request_id", "")))
    return codes or None


def _cursor_int(cursor: Mapping[str, object], key: str, limit: int) -> int:
    value = cursor.get(key, 0)
    return value if isinstance(value, int) and 0 <= value <= limit else 0


def unit_token_trace(
    *,
    stage_id: int,
    output: object,
    cursor: dict[str, object],
    runtime_config: Mapping[str, object],
    steps: Sequence[object] = (),
) -> dict[str, object] | None:
    """Per-unit token ids of the Thinker (Stage 0) and the Talker (Stage 1).

    Thinker: the scheduler's prompt ids are placeholders. The worker ships
    the ids it actually appended (``<unit>``, the audio placeholders, the
    re-fed previous terminator and ``</unit>``; on the first unit the
    session context, reported as the prompt) in the output's multimodal
    metadata as ``duplex_prompt_token_ids``: one prompt-length row per
    segment, accumulated across segments, so this unit's ids are its tail
    (the colocated NPU deploy ships the row packed; it is decoded here).
    Without that row (or with one shorter than the unit's prompt delta) the
    placeholders are reported labelled ``placeholder:<id>``, never as pieces.
    Output: the delta of the cumulative generated ids.

    Talker: input is the bridge's hand-off with the boundary the Talker
    appends (``record_handoff``); output the codec frames the segment's
    outputs carried to the orchestrator, if any (``steps``, from
    ``talker_step_codes``), labelled ``s3:<id>``. The completion's
    ``token_ids`` are not codec ids (the K-step Talker's are its stop head's
    control ids) and are never reported.

    Code2Wav (called per output, as the clock credits it to a unit): input is
    the codec frames the chunk decoded (``meta.codec_ids``), labelled
    ``s3:<id>``; in the default deploy this is where the Talker's codec stream
    is visible. Its output is audio and is not traced.
    """
    completion = first_completion(output)
    generated = token_id_list(getattr(completion, "token_ids", None)) if completion is not None else []
    prompt = token_id_list(getattr(output, "prompt_token_ids", None))
    request_id = getattr(output, "request_id", None)
    first_segment = "seen" not in cursor
    if cursor.get("request_id") != request_id:
        # A new stage request (a new epoch) restarts the cumulative ids.
        cursor["request_id"], cursor["output_len"], cursor["prompt_len"] = request_id, 0, 0
    cursor["seen"] = True
    output_start = _cursor_int(cursor, "output_len", len(generated))
    prompt_start = _cursor_int(cursor, "prompt_len", len(prompt))
    cursor["output_len"], cursor["prompt_len"] = len(generated), len(prompt)
    new_output = generated[output_start:]
    new_prompt_len = len(prompt) - prompt_start
    if stage_id == 0:
        snapshot = multimodal_output(output, completion).get("duplex_prompt_token_ids")
        real = token_id_list(unpack_duplex_prompt_ids(snapshot))
        unit_input: list[object]
        if 0 < new_prompt_len <= len(real):
            unit_input = list(real[-new_prompt_len:])
        else:
            # The worker's ids are missing or shorter than this unit's prompt delta: what the
            # scheduler saw are placeholders, labelled so, as for the Talker below, rather
            # than rendered as if they were the tokens the model consumed.
            unit_input = [[token_id, f"placeholder:{token_id}"] for token_id in prompt[prompt_start:]]
        trace: dict[str, object] = {"stage": "thinker", "input": unit_input, "output": new_output}
        context_len = runtime_config.get("duplex_first_append_context_tokens")
        # Only the session's first segment carries the context; a later
        # Stage-0 window rebuild (sliding window) is reported whole.
        if first_segment and isinstance(context_len, int) and 0 < context_len <= len(unit_input):
            trace["prompt_input"] = unit_input[:context_len]
            trace["input"] = unit_input[context_len:]
        return trace
    if stage_id == 1:
        handoff = pop_handoff(request_id) if isinstance(request_id, str) else None
        talker_input: list[object]
        if handoff is not None:
            talker_input = handoff
        else:
            talker_input = [[token_id, f"placeholder:{token_id}"] for token_id in prompt[prompt_start:]]
        codes = [int(code) for step in steps if isinstance(step, list) for code in step]
        return {
            "stage": "talker",
            "input": talker_input,
            "output": [[code, f"s3:{code}"] for code in codes],
        }
    if stage_id == 2:
        frames = code2wav_codec_ids(output)
        if not frames:
            return None
        return {"stage": "code2wav", "input": [[code, f"s3:{code}"] for code in frames]}
    return None


__all__ = [
    "TRACE_TOKENS_KEY",
    "TTS_AUDIO_BOS_ID",
    "TTS_TEXT_EOS_ID",
    "code2wav_codec_ids",
    "is_traced",
    "pop_handoff",
    "record_handoff",
    "start",
    "stop",
    "talker_boundary_ids",
    "talker_step_codes",
    "unit_token_trace",
]
