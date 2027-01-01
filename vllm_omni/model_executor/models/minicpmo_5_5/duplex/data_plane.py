# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Project completed tool spans separately from speech and private reasoning."""

from collections.abc import Iterator

from tokenizers.decoders import DecodeStream

from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
from vllm_omni.model_executor.common.request_outputs import first_completion
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import (
    MiniCPMO45DataPlaneSession,
    _output_stage_metrics,
    _runtime_result,
    _stage0_snapshot_ids,
)

from .tools import ToolProtocol, ToolStream


class MiniCPMO55DataPlane(MiniCPMO45DataPlaneSession):
    _audio_can_open_turn = True

    def __init__(self, encode_audio):
        super().__init__(encode_audio)
        self.streams: dict[str, ToolStream] = {}
        self._frame_prefixes: dict[str, int] = {}
        self._call_sequences: dict[str, Iterator[int]] = {}

    def start_tool_stream(
        self, session_id: str, request_id: str, protocol: ToolProtocol, tools: list[dict], final: bool = True
    ) -> None:
        stream = self.streams.get(request_id)
        if stream is None:
            stream = ToolStream.create(protocol, tools)
            stream.sequence = self._call_sequences.setdefault(session_id, stream.sequence)
            self.streams[request_id] = stream
        stream.unit_finals.append(final)

    def note_frame_prefix(self, request_id: str):
        self._frame_prefixes[request_id] = self._frame_prefixes.get(request_id, 0) + 1

    def close_request(self, request_id):
        self._frame_prefixes.pop(request_id, None)
        self.streams.pop(request_id, None)
        super().close_request(request_id)

    def close_session(self, session_id, *, active_request_id=None):
        self._call_sequences.pop(session_id, None)
        super().close_session(session_id, active_request_id=active_request_id)
        for request_id in self.streams.keys() | self._frame_prefixes.keys():
            if self.request_belongs_to_session(request_id, session_id):
                self.close_request(request_id)

    def final_stage0_is_listen(self, output: object) -> bool:
        stream = self.streams.get(getattr(output, "request_id", None))
        if stream is None:
            return super().final_stage0_is_listen(output)
        _, ids = _stage0_snapshot_ids(first_completion(output), stream.consumed)
        unit = stream.protocol.parse_unit(ids)
        return unit is not None and unit.model_listen

    def project_output(self, output, *, context=None):
        request_id = getattr(output, "request_id", None)
        stream = self.streams.get(request_id)
        if stream is None and request_id in self._frame_prefixes and getattr(output, "stage_id", 0) == 0:
            for event in super().project_output(output, context=context):
                if not event.get("is_listen"):
                    yield event
                    continue
                self._frame_prefixes[request_id] -= 1
                if not self._frame_prefixes[request_id]:
                    del self._frame_prefixes[request_id]
                if context is not None and context.auto_responds:
                    yield event
            return
        if stream is None or getattr(output, "stage_id", 0) not in (None, 0):
            yield from super().project_output(output, context=context)
            return

        completion = first_completion(output)
        end, ids = _stage0_snapshot_ids(completion, stream.consumed)
        if not ids:
            return
        context = context or DuplexDataPlaneContext()
        turn_id = context.model_turn_id
        if turn_id is None:
            turn_id = (
                context.active_response_turn_id if context.active_response_turn_id is not None else context.turn_id
            )
        metrics = _output_stage_metrics(output)

        def result(*, include_model_turn_id: bool = True, **values):
            nonlocal metrics
            if include_model_turn_id:
                values["model_turn_id"] = turn_id
            event = _runtime_result(stage_role="llm", data_plane_request_id=request_id, **values)
            if metrics is not None:
                event["stage_metrics"], metrics = metrics, None
            return event

        start = 0
        for index, token in enumerate(ids):
            if token != stream.protocol.stop:
                continue
            current = ids[start : index + 1]
            start = index + 1
            stream.consumed += len(current)
            unit = stream.protocol.parse_unit(current)
            if unit is None:
                stream.fragment = None
                stream.decoder = None
                yield result(
                    error_code="runtime_data_plane_unterminated_unit", error="Missing MiniCPM-o spoken slot boundary."
                )
                return
            final = stream.unit_finals.popleft() if stream.unit_finals else True
            for event in stream.feed(current[unit.non_spoken]):
                yield result(**event)
            if unit.model_listen or unit.empty_spoken:
                if not context.auto_responds and not final:
                    continue
                defer_future_listen_turn = (
                    not self.thinker_only
                    and context.auto_responds
                    and context.active_response_id is not None
                    and context.active_response_turn_id is not None
                    and turn_id is not None
                    and turn_id > context.active_response_turn_id
                )
                yield result(
                    include_model_turn_id=not defer_future_listen_turn,
                    is_listen=True,
                    model_listen=unit.model_listen,
                    listen_source="model_listen" if unit.model_listen else "empty_input_unit",
                    end_of_turn=False,
                )
            elif self.thinker_only:
                if self.tokenizer is None:
                    yield result(
                        error_code="runtime_data_plane_missing_tokenizer",
                        error="MiniCPM-o Stage0 text projection requires a fast tokenizer.",
                    )
                    return
                if stream.decoder is None:
                    stream.decoder = DecodeStream(skip_special_tokens=True)
                spoken = current[unit.spoken][1:]
                text = "".join(stream.decoder.step(self.tokenizer, token_id) or "" for token_id in spoken)
                turn_end = stream.protocol.turn_end in spoken
                if text:
                    yield result(is_listen=False, text=text, end_of_turn=False)
                yield result(is_listen=False, text="", end_of_turn=turn_end, segment_complete=not turn_end)
                if turn_end:
                    turn_id += 1
                    stream.decoder = None

        reason = getattr(completion, "finish_reason", None)
        if start < len(ids) and (getattr(output, "finished", False) or reason is not None):
            stream.consumed = end
            stream.fragment = None
            stream.decoder = None
            yield result(
                error_code="runtime_data_plane_unterminated_unit",
                error=f"MiniCPM-o Stage0 stopped without a unit terminator (finish_reason={reason!r}).",
            )
