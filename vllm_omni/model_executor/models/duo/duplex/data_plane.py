# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Publish owned AV bytes; retain child ownership until the clean KV ACK."""

from collections.abc import Mapping

from vllm_omni.engine.duplex.contracts import duplex_resource_request_belongs_to_session
from vllm_omni.engine.duplex.plugin import DuplexDataPlane, DuplexDataPlaneContext

from .av_output import SAMPLE_RATE, sample_boundary


class DuoDataPlane(DuplexDataPlane):
    def __init__(self):
        self.codec_stage_id = 2
        self.requests, self.states = set(), {}

    def begin_request(self, request_id):
        self.requests.add(request_id)

    def bind_state(self, request_id, state):
        self.states[request_id] = state
        self.requests.add(request_id)

    def is_terminal(self, request_id):
        return request_id is not None and request_id not in self.requests

    def mark_terminal(self, request_id):
        self.close_stream(request_id)

    def owner_request_id(self, request_id):
        state = self.states.get(request_id)
        return getattr(state, "parent_request_id", request_id)

    def close_stream(self, request_id):
        self.requests.discard(request_id)
        state = self.states.pop(request_id, None)
        if state is None:
            return
        if hasattr(state, "owner"):
            return
        state.close()
        for child_id, child in list(self.states.items()):
            if getattr(child, "owner", None) is state:
                self.requests.discard(child_id)
                self.states.pop(child_id, None)

    def close_session(self, session_id, *, active_request_id=None):
        for rid in list(set(self.requests) | set(self.states)):
            if duplex_resource_request_belongs_to_session(rid, session_id):
                self.close_stream(rid)

    def project(self, result, *, context=None):
        if not isinstance(result, Mapping):
            return
        context = context or DuplexDataPlaneContext()
        for output in result.get("data_plane_outputs", ()):
            if output.stage_id != self.codec_stage_id:
                continue
            chunk = self.states.get(output.request_id)
            if chunk is None or not hasattr(chunk, "owner"):
                continue
            owner = chunk.owner
            mm = output.custom_output
            media = mm["metadata"]
            identity = (media["session_id"], media["fence"], media["block"])
            if identity != (chunk.session_id, context.epoch, owner.next_publish):
                raise ValueError("Stale or out-of-order Duo codec output")
            if media["block"] != chunk.next_block:
                raise ValueError("Duo Codec returned a different block")
            packet = mm["payload"]
            owner.inflight.pop(chunk.next_block)
            owner.next_publish += 1
            owner.capacity.release()
            # The session opens a response while handling its first packet.
            # Supply duration deltas so that opening cannot reset the AV clock.
            packet["audio_duration_ms"] = (
                sample_boundary(chunk.next_block + 1) * 1000 // SAMPLE_RATE
                - sample_boundary(chunk.next_block) * 1000 // SAMPLE_RATE
            )
            packet["video"]["action"] = "wait" if chunk.current_text == "<wait>" else "speak"
            yield dict(
                supported=True,
                data_plane_request_id=chunk.parent_request_id,
                completed_request_ids=[output.request_id],
                text="" if chunk.current_text == "<wait>" else chunk.current_text,
                end_of_turn=chunk.final,
                audio_complete=chunk.final,
                model_turn_id=context.active_response_turn_id
                if context.active_response_turn_id is not None
                else context.turn_id,
                runtime_impl="duo",
                uses_model_runner_scheduler=True,
                runner_kv_backed=True,
                **packet,
            )
