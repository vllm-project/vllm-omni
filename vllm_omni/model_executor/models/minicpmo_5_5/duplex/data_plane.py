# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Project completed tool spans separately from speech and private reasoning."""

from collections.abc import Iterator

from vllm_omni.model_executor.common.request_outputs import first_completion
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import (
    MiniCPMO45DataPlaneSession,
    _runtime_result,
    _stage0_snapshot_ids,
)

from .tools import ToolProtocol, ToolStream


class MiniCPMO55DataPlane(MiniCPMO45DataPlaneSession):
    def __init__(self, encode_audio):
        super().__init__(encode_audio)
        self.streams: dict[str, ToolStream] = {}
        self._call_sequences: dict[str, Iterator[int]] = {}

    def start_tool_stream(self, session_id: str, request_id: str, protocol: ToolProtocol, tools: list[dict]) -> None:
        if request_id in self.streams:
            return
        # The session ledger retains call IDs across cancellations. Only the
        # token cursor and the unfinished XML fragment belong to the request.
        stream = ToolStream.create(protocol, tools)
        stream.sequence = self._call_sequences.setdefault(session_id, stream.sequence)
        self.streams[request_id] = stream

    def close_request(self, request_id):
        self.streams.pop(request_id, None)
        super().close_request(request_id)

    def close_session(self, session_id, *, active_request_id=None):
        self._call_sequences.pop(session_id, None)
        super().close_session(session_id, active_request_id=active_request_id)
        for request_id in list(self.streams):
            if self.request_belongs_to_session(request_id, session_id):
                self.close_request(request_id)

    def project_output(self, output, *, context=None):
        request_id = getattr(output, "request_id", None)
        stream = self.streams.get(request_id)
        if stream is None or getattr(output, "stage_id", 0) not in (None, 0):
            yield from super().project_output(output, context=context)
            return

        protocol = stream.protocol
        completion = first_completion(output)
        end, ids = _stage0_snapshot_ids(completion, stream.consumed)
        if not ids or ids[-1] != protocol.stop:
            return
        stream.consumed = end
        split = ids.index(protocol.spoken_end)
        for event in stream.feed(ids[split + 1 :]):
            yield _runtime_result(stage_role="llm", data_plane_request_id=request_id, **event)
        if ids[0] == protocol.listen:
            yield _runtime_result(
                stage_role="llm",
                data_plane_request_id=request_id,
                is_listen=True,
                model_listen=True,
                listen_source="model_listen",
                end_of_turn=False,
            )
        elif self.thinker_only:
            text = protocol.tokenizer.decode(ids[1:split], skip_special_tokens=True)
            yield _runtime_result(
                stage_role="llm",
                data_plane_request_id=request_id,
                is_listen=False,
                text=text,
                end_of_turn=protocol.turn_end in ids[:split],
            )
