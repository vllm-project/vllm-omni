# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audio-in, text or speech-out Realtime adapter for LLaDA3.0-Live."""

import asyncio
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from transformers import AutoTokenizer
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan
from vllm_omni.engine.duplex.plugin import DefaultDuplexModelSessionState, DuplexModelPlugin, DuplexRuntimeConfigError
from vllm_omni.model_executor.common.duplex.data_plane import CumulativeAudioTextDataPlane
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload
from vllm_omni.model_executor.common.duplex.pcm_buffer import FixedFramePcmAppendBuffer
from vllm_omni.model_executor.common.request_outputs import coerce_int, multimodal_output, unwrap_request_output

from .audio import SAMPLES
from .protocol import MAX_OUTPUT, SpeechText
from .session import ThinkerSession


@dataclass
class _Stream:
    session: ThinkerSession
    speech: SpeechText
    block: list[int] = field(default_factory=list)
    controls: deque[int | None] = field(default_factory=deque)
    pending_control: int | None = None
    muted: bool = False
    listening: bool = True
    epoch: int = 0
    active: bool = False
    attributes: list[str] = field(default_factory=list)
    projections: deque = field(default_factory=deque)


def thinker_to_talker(source_outputs, prompt, requires_multimodal_data, streaming_context):
    unit = streaming_context.bridge_states.pop("llada_speech", None)
    if unit is None:
        return []
    return [{"prompt_token_ids": [0], "model_intermediate_buffer": {"llada_speech": unit}}]


class LiveDataPlane(CumulativeAudioTextDataPlane):
    audio_output_is_delta = True

    def __init__(self, encode_audio):
        super().__init__(encode_audio)
        self.streams: dict[str, _Stream] = {}

    def close_stream(self, request_id):
        super().close_stream(request_id)
        stream = self.streams.pop(request_id, None)
        if stream:
            stream.session.close()

    def close_session(self, session_id, *, active_request_id=None):
        super().close_session(session_id, active_request_id=active_request_id)
        for key in list(self.streams):
            if key not in self._requests:
                self.close_stream(key)

    def _project_output(self, output, *, context):
        request, completion = unwrap_request_output(output)
        key = request.request_id
        stream = self.streams.get(key)
        if stream is None or completion is None:
            return None
        if getattr(output, "stage_id", 0) == 1:
            mm = multimodal_output(request, completion)
            meta = mm.get("meta", {})
            if (
                coerce_int(meta.get("duplex_audio_cache_epoch", mm.get("meta.duplex_audio_cache_epoch")))
                != stream.epoch
            ):
                return None
            result = super()._project_output(output, context=context)
            if coerce_int(meta.get("turn_end", mm.get("meta.turn_end"))):
                if result is None:
                    result = self._event(key, "", False, True)
                    result["stage_role"] = "talker"
                result["end_of_turn"] = True
            return result
        if stream.projections:
            return stream.projections.popleft()
        return self.parse(key, stream, completion, None)

    def parse(self, key, stream, completion, bridge):
        if stream.session.closed:
            return None
        try:
            return self._parse_block(key, stream, completion, bridge)
        except ValueError:
            # A bad completion must not kill the orchestrator or leak task tokens.
            stream.session.close()
            stream.epoch += 1
            return dict(
                data_plane_request_id=key,
                error_code="invalid_thinker_segment",
                error="Invalid Thinker segment. Open a new session.",
                end_of_turn=True,
            )

    def _parse_block(self, key, stream, completion, bridge):
        protocol = stream.session.protocol
        stream.block.extend(completion.token_ids)
        if not stream.block or stream.block[-1] != protocol.end:
            if len(stream.block) >= MAX_OUTPUT or getattr(completion, "finish_reason", None) is not None:
                raise ValueError("Incomplete Thinker segment")
            return None
        if not stream.controls:
            raise ValueError("Unexpected Thinker segment")
        decision = protocol.parse(stream.block)
        stream.block.clear()
        control = stream.controls.popleft()
        text = stream.speech.push(decision)
        listen = decision.state == "listen"
        ending = decision.ends_speech
        if bridge is not None:
            stream.attributes.extend(decision.attributes)
            if control is not None or (listen and not stream.listening):
                stream.epoch += 1
            stream.listening = listen
            if control is not None or stream.muted:
                stream.muted = not ending
                stream.attributes.clear()
                stream.speech.pending.clear()
                if control is not None:
                    stream.active = False
                    bridge["llada_speech"] = dict(epoch=stream.epoch, text="", end=False, interrupt=True, attributes=[])
                    return dict(self._event(key, "", True, False), interruption_completed=True, model_turn_id=control)
                return None
            if text or (ending and stream.active):
                bridge["llada_speech"] = dict(
                    epoch=stream.epoch, text=text, end=ending, interrupt=listen, attributes=list(stream.attributes)
                )
                stream.active = not ending
                stream.attributes.clear()
            if ending:
                stream.attributes.clear()
            # A normal turn closes only after Stage 1 emits the codec tail.
            ending = listen
        return self._event(key, text, listen, ending)

    def _event(self, key, text, listen, ending):
        return dict(
            supported=True,
            stage_role="thinker",
            data_plane_request_id=key,
            is_listen=listen,
            model_listen=listen,
            text=text,
            audio_data="",
            end_of_turn=ending,
            uses_model_runner_scheduler=True,
            runner_kv_backed=True,
            runtime_impl=self.runtime_impl,
            owned_runtime=False,
        )


class LLaDA3LivePlugin(DuplexModelPlugin):
    projects_intermediate_outputs = True
    plugin_id = "llada3_live"
    silence_continuation_samples = SAMPLES
    private_runtime_config_keys = frozenset({"llada_instructions"})

    def __init__(self, encode_audio):
        super().__init__(encode_audio)
        self.data_plane = LiveDataPlane(encode_audio)
        self.tokenizer = None

    def capabilities(self, *, max_sessions):
        audio = self._pipeline_config is not None and len(self._pipeline_config.stages) == 2
        modalities = ("text", "audio") if audio else ("text",)
        return DuplexCapabilities(
            supported_output_modalities=frozenset(modalities),
            default_output_modalities=modalities,
            supports_stage_connector_handoff=audio,
            optional_input_modalities=frozenset(),
            supports_model_native_turn_policy=True,
            supports_external_turn_signal=False,
            supports_client_commit=False,
            supports_barge_in=audio,
            supports_playback_ack=False,
            supports_input_append=True,
            supports_replace_latest_chunk=False,
            supports_reencode_context=False,
            supports_turn_commit_only=False,
            supports_model_internal_state=True,
            supports_stage_resumption=True,
            supports_core_resumable_request=True,
            supports_independent_io_streams=True,
            supports_realtime_endpoint=True,
            supports_multi_session=max_sessions > 1,
            supports_multi_session_same_replica=max_sessions > 1,
            supports_session_lease=True,
            session_admission_mode="engine_managed",
            requires_model_runner_kv=True,
            adapter_patterns=["scheduler_data_plane"],
            signal_sources=["model_native"],
            chunk_period_ms=400,
        )

    def interruption_payload(self):
        # One ordered silent tick keeps the Thinker history and audio clock
        # intact while the cancelled reply is muted through its next boundary.
        if self._pipeline_config is not None and len(self._pipeline_config.stages) == 2:
            return dict(self.silence_unit_payload(), llada_interrupt=True)
        return None

    def create_session_state(self):
        return DefaultDuplexModelSessionState(
            audio_buffer=FixedFramePcmAppendBuffer(
                sample_rate_hz=16000, frame_samples=SAMPLES, chunk_period_ms=400, model=self.plugin_id
            )
        )

    async def prepare_runtime_config(self, config, *, model_config):
        self.validate_client_extra_body(config.extra_body)
        if model_config is None:
            raise DuplexRuntimeConfigError("Missing Thinker configuration")
        if self.tokenizer is None:
            self.config = model_config.hf_config
            self.tokenizer = await asyncio.to_thread(
                AutoTokenizer.from_pretrained, model_config.tokenizer or model_config.model, trust_remote_code=False
            )
        return {"llada_instructions": config.instructions}

    def runtime_config_for_update(self, config, current):
        self.validate_client_extra_body(config.extra_body)
        if config.instructions != current["llada_instructions"]:
            raise DuplexRuntimeConfigError("Start a new session to change the system prompt")
        return dict(current)

    def configure_sampling_params(self, *, runtime_config, defaults):
        if not defaults:
            return defaults
        stages = (
            SamplingParams(
                temperature=0,
                max_tokens=MAX_OUTPUT,
                detokenize=False,
                stop_token_ids=[self.tokenizer.eos_token_id] if self.tokenizer is not None else [],
                output_kind=RequestOutputKind.DELTA,
            ),
        )

        if len(defaults) == 2:
            stages += (
                SamplingParams(temperature=0, max_tokens=1, detokenize=False, output_kind=RequestOutputKind.DELTA),
            )
        return stages

    def plan_append(self, *, request_id, fence, runtime_config, payload, **kwargs):
        raw = decode_pcm_f32le_payload(payload, sample_rate_hz=16000, exact_samples=SAMPLES, model=self.plugin_id)
        if request_id not in self.data_plane.streams:
            session = ThinkerSession(self.config, self.tokenizer, system_prompt=runtime_config["llada_instructions"])
            self.data_plane.streams[request_id] = _Stream(session, SpeechText(self.tokenizer))
        stream = self.data_plane.streams[request_id]
        stream.pending_control = fence.turn_id if payload.get("llada_interrupt") else None
        prompt = stream.session.queued_prompt(np.frombuffer(raw, dtype="<f4").copy())
        prompt["model_intermediate_buffer"].update(request_id=request_id, global_request_id=[fence.session_id])
        return DuplexAppendPlan(prompt=prompt)

    def commit_append_plan(self, request_id):
        stream = self.data_plane.streams[request_id]
        stream.session.accept_queued_prompt()
        stream.controls.append(stream.pending_control)

    def decide_output(self, *, stage_id, final_stage_id, output, streaming_context=None, **kwargs):
        if stage_id == 0 and final_stage_id == 1:
            request, completion = unwrap_request_output(output)
            key = request.request_id
            stream = self.data_plane.streams.get(key)
            if stream is not None and completion is not None:
                projection = self.data_plane.parse(key, stream, completion, streaming_context.bridge_states)
                stream.projections.append(projection)
        return None
