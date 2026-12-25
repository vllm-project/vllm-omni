# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-v5 Realization through official duplex sessions and resident stage engines."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pybase64
import torch
from PIL import Image

from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan
from vllm_omni.engine.duplex.plugin import DuplexModelPlugin, DuplexRuntimeConfigError, PartialStageForward
from vllm_omni.model_executor.models.duo.frame_v5 import NativeFrameV5Serializer, bind_intent_protocol
from vllm_omni.model_executor.models.duo.h50_connector import H50Connector
from vllm_omni.model_executor.models.duo.token_mask import forbidden_token_ids
from vllm_omni.model_executor.stage_input_processors.duo import multimodal_payload

from .data_plane import DuoDataPlane
from .input import DuoInputBuffer
from .session import DuoChunkState, DuoSessionState


class DuoDuplexPlugin(DuplexModelPlugin):
    plugin_id = "duo"
    private_runtime_config_keys = frozenset({"reference", "adapter_path", "model", "assistant_description"})

    def __init__(self, encode_audio):
        self.data_plane = DuoDataPlane()
        self.processor = self.tokenizer = self.reference = None
        self.intent_stage_id, self.realization_stage_id, self.codec_stage_id = 0, 1, 2
        self._processor_lock = asyncio.Lock()

    def configure_pipeline(self, pipeline_config):
        stages = {s.model_stage: s.stage_id for s in pipeline_config.stages}
        self.intent_stage_id, self.realization_stage_id, self.codec_stage_id = (
            stages[k] for k in ("intent", "realization", "codec")
        )
        self.data_plane.codec_stage_id = self.codec_stage_id

    def model_state_session_key(self, session_id, epoch):
        return f"{session_id}/epoch/{epoch}"

    def model_state_stage_ids(self):
        return frozenset((self.realization_stage_id, self.codec_stage_id))

    def create_session_state(self):
        return DuoSessionState(audio_buffer=DuoInputBuffer(max_frames=self._frames_per_block()))

    def capabilities(self, *, max_sessions):
        return DuplexCapabilities(
            supports_input_append=True,
            supports_replace_latest_chunk=False,
            supports_reencode_context=False,
            supports_turn_commit_only=True,
            supports_core_resumable_request=True,
            supports_concurrent_turn_requests=True,
            supports_stage_resumption=True,
            supports_scheduler_native_append=True,
            supports_model_internal_state=True,
            required_input_modalities=frozenset(),
            optional_input_modalities=frozenset({"video"}),
            supports_independent_io_streams=True,
            supports_realtime_endpoint=True,
            supports_multi_session=max_sessions > 1,
            supports_multi_session_same_replica=max_sessions > 1,
            supports_session_lease=True,
            supports_session_resume=True,
            session_admission_mode="engine_managed",
            supports_text_only_turn=False,
            adapter_patterns=["frame_v5_append"],
            signal_sources=["client_event", "server_policy"],
            stage_handoff_transport="inline_tensor_payload",
            chunk_period_ms=round(self._frames_per_block() * 1000 / 24),
            target_barge_in_latency_ms=None,
        )

    async def prepare_runtime_config(self, config, *, model_config):
        self.validate_client_extra_body(config.extra_body)
        async with self._processor_lock:
            if self.processor is None:
                path = os.environ.get("VLLM_OMNI_DUO_SESSION_CONFIG")
                if not path:
                    raise DuplexRuntimeConfigError("Server must set VLLM_OMNI_DUO_SESSION_CONFIG")
                options = json.loads(Path(path).read_text())
                from transformers import AutoProcessor, AutoTokenizer

                tokenizer = await asyncio.to_thread(AutoTokenizer.from_pretrained, options["tokenizer"])
                await asyncio.to_thread(
                    bind_intent_protocol,
                    tokenizer,
                    options["tokenizer"],
                    options["intent_protocol_manifest"],
                )
                processor = await asyncio.to_thread(AutoProcessor.from_pretrained, options["processor"])
                reference = torch.load(options["reference_latent"], map_location="cpu", weights_only=True)
                if (
                    not isinstance(reference, torch.Tensor)
                    or reference.ndim != 4
                    or reference.shape[:2] != (24, 1)
                    or not torch.isfinite(reference).all()
                ):
                    raise DuplexRuntimeConfigError("Server reference latent has invalid geometry")
                if model_config is None:
                    raise DuplexRuntimeConfigError("Realization requires its Intent model configuration")
                native_mask = getattr(model_config.hf_config, "duo_forbidden_token_ids", None)
                if native_mask is not None and native_mask != forbidden_token_ids(tokenizer):
                    raise DuplexRuntimeConfigError("Native Intent hard mask differs from the session tokenizer")
                max_rows = min(model_config.max_model_len, options.get("intent_window_tokens", 32768))
                eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
                self.options, self.tokenizer, self.reference = options, tokenizer, reference
                self.max_rows, self.eos, self.processor = max_rows, eos, processor
        return self.runtime_config_for_update(config, {})

    def runtime_config_for_update(self, config, current):
        self.validate_client_extra_body(config.extra_body)
        from vllm_omni.protocol.realtime.formats import realtime_output_format

        if realtime_output_format(config.response_format) != "pcm16" or config.speed not in (None, 1, 1.0):
            raise DuplexRuntimeConfigError("Realization synchronized AV requires pcm16 at native speed")
        requested = (config.extra_body or {}).get("realtime_session_payload", {})
        requested_format = requested.get("output_audio_format") or requested.get("response_format")
        if requested_format is not None:
            from vllm_omni.protocol.realtime.formats import parse_realtime_audio_format

            fmt, rate = parse_realtime_audio_format(requested_format)
            if fmt != "pcm16":
                raise DuplexRuntimeConfigError("Realization synchronized AV requires pcm16 at native speed")
            if rate not in (None, 32000):
                raise DuplexRuntimeConfigError("Realization AV requires audio.output.format audio/pcm at rate 32000")
        audio = (config.extra_body or {}).get("realtime_audio", {})
        if audio:
            from vllm_omni.protocol.realtime.formats import parse_realtime_audio_format

            output = audio.get("output", {})
            fmt, rate = parse_realtime_audio_format(output.get("format", config.response_format))
            rate = rate or output.get("sample_rate_hz") or output.get("sample_rate")
            if fmt != "pcm16" or rate != 32000:
                raise DuplexRuntimeConfigError("Realization AV requires audio.output.format audio/pcm at rate 32000")
        seed = (config.extra_body or {}).get("realization_seed", current.get("generation_seed"))
        if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**32 - 1):
            raise DuplexRuntimeConfigError("Realization seed must be an integer between 0 and 4294967295")
        return {
            "generation_seed": seed,
            "initial_user_text": config.initial_user_text or (config.extra_body or {}).get("duplex_initial_user_text"),
            "max_tokens": min(config.max_tokens or 128, 128),
        }

    @staticmethod
    def _frames_per_block():
        return 17

    def configure_sampling_params(self, *, runtime_config, defaults):
        from vllm.sampling_params import RequestOutputKind

        params = []
        for stage_id, value in enumerate(defaults):
            value = value.clone()
            if stage_id == self.intent_stage_id:
                value.temperature = 0.0
                value.max_tokens = runtime_config.get("max_tokens", 128)
                value.detokenize = False
                if self.tokenizer is not None:
                    value.stop_token_ids = [self.eos]
                value.allowed_token_ids = None
                value.output_kind = RequestOutputKind.CUMULATIVE
            if stage_id == self.realization_stage_id:
                value.num_inference_steps = 4
            params.append(value)
        return tuple(params)

    def prepare_prompt_config(self, config, *, state, payload):
        return {**config, "realization_session_state": state}

    def _initialize_epoch(self, state, request_id, fence, runtime_config):
        state.close()
        state.consumed_input_items = set()
        state.fence = fence.epoch
        state.session_id = self.model_state_session_key(fence.session_id, fence.epoch)
        state.request_id = request_id
        state.next_block = state.next_publish = state.sampled_rows = state.history_cursor = 0
        state.generation_seed = runtime_config.get("generation_seed")
        state.connector = (
            H50Connector(request_id, fence.epoch, max_rows=self.max_rows) if request_id is not None else None
        )
        state.reference = self.reference
        state.description = self.options["assistant_description"]
        state.serializer = NativeFrameV5Serializer(
            self.tokenizer,
            self.processor,
            assistant_description=state.description,
            total_frames=self.max_rows * self._frames_per_block(),
        )
        state.intent_ready = asyncio.Event()
        state.intent_ready.set()
        state.capacity = asyncio.Semaphore(1)

    async def prepare_append_plan(self, **kwargs):
        state = kwargs["session_config"]["realization_session_state"]
        fence = kwargs["fence"]
        if state.fence != fence.epoch:
            self._initialize_epoch(state, kwargs["request_id"], fence, kwargs["runtime_config"])
        elif state.request_id is None:
            state.request_id = kwargs["request_id"]
            state.connector = H50Connector(state.request_id, fence.epoch, max_rows=self.max_rows)
        ready, capacity = state.intent_ready, state.capacity
        await ready.wait()
        await capacity.acquire()
        try:
            if state.fence != fence.epoch or state.connector.closed:
                raise DuplexRuntimeConfigError("Pipeline epoch was cancelled before admission")
            ready.clear()
            preparation = kwargs["session_config"].get("_duplex_input_preparation")
            if preparation is None:
                rgb = await asyncio.to_thread(
                    self._prepare_camera_frames,
                    kwargs["payload"].get("video_frames") or [],
                    self._frames_per_block(),
                    state.last_frames,
                    self.options.get("camera_frame_size", (320, 384)),
                )
            else:
                rgb = await preparation
            if state.fence != fence.epoch or state.connector.closed:
                raise DuplexRuntimeConfigError("Pipeline epoch was cancelled during CPU preparation")
            plan = self.plan_append(**kwargs, prepared_rgb=rgb)
            return plan
        except BaseException:
            capacity.release()
            ready.set()
            raise

    @staticmethod
    def _prepare_camera_frames(frames, block_frames, last_frames, target_size=(320, 384)):
        """Decode owned camera observations without mutating session state."""
        decoded = []
        for encoded in frames[-block_frames:]:
            if encoded.startswith("data:"):
                encoded = encoded.split(",", 1)[1]
            with Image.open(io.BytesIO(pybase64.b64decode(encoded, validate=True))) as image:
                image = image.convert("RGB")
                if target_size is not None:
                    image = image.resize(target_size)
                decoded.append(np.asarray(image).copy())
        if decoded:
            return np.stack([decoded[0]] * (block_frames - len(decoded)) + decoded)
        if last_frames is not None:
            return last_frames.copy()
        raise DuplexRuntimeConfigError("The first Realization observation requires camera frames")

    def plan_append(
        self,
        *,
        request_id,
        fence,
        session_config,
        runtime_config,
        seq,
        turn_seq,
        payload,
        final,
        sampling_params,
        prepared_rgb=None,
    ):
        if not final or not isinstance(payload, Mapping):
            raise DuplexRuntimeConfigError("Realization requires committed causal observations")
        self.data_plane.begin_request(request_id)
        state = session_config["realization_session_state"]
        if state.fence != fence.epoch:
            self._initialize_epoch(state, request_id, fence, runtime_config)
        if state.request_id is None:
            state.request_id = request_id
            state.connector = H50Connector(request_id, fence.epoch, max_rows=self.max_rows)
        if state.connector.closed:
            raise DuplexRuntimeConfigError("This Realization epoch was invalidated; cancel or reopen before appending")
        if state.busy:
            raise DuplexRuntimeConfigError("Previous Realization clean/codec block still owns session credit")
        block_frames = self._frames_per_block()
        rgb = prepared_rgb
        if rgb is None:
            rgb = self._prepare_camera_frames(
                payload.get("video_frames") or [],
                block_frames,
                state.last_frames,
                self.options.get("camera_frame_size", (320, 384)),
            )
        history = session_config.get("conversation", [])
        user_text = []
        if state.next_block == 0 and runtime_config.get("initial_user_text"):
            user_text.append(runtime_config["initial_user_text"])
        input_items = session_config.get("input_items")
        if input_items is not None:
            selected = [
                (item_id, message) for item_id, message in input_items if item_id not in state.consumed_input_items
            ]
            state.consumed_input_items.update(item_id for item_id, _ in selected)
            observations = [message for _, message in selected]
        else:
            observations = history[state.history_cursor :]
        for message in observations:
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                user_text.append(content)
            elif isinstance(content, list):
                user_text.extend(
                    p.get("text", p.get("transcript", ""))
                    for p in content
                    if p.get("type") in ("text", "input_text", "audio_url")
                )
        ids = self.tokenizer.encode("\n".join(user_text), add_special_tokens=False)
        fragment = state.serializer.fragment(rgb, frame_start=state.next_block * block_frames, user_token_ids=ids)
        # The extra sampled EOS computes the body tail's KV and H50.
        sampling_params.max_tokens = runtime_config["max_tokens"] + 1
        start = len(state.ledger) + len(fragment.expected_token_ids)
        if start + sampling_params.max_tokens > self.max_rows:
            raise DuplexRuntimeConfigError("Realization Intent context exhausted")
        sampling_params.extra_args = {
            **(sampling_params.extra_args or {}),
            "realization_action": {
                "start": start,
                "limit": runtime_config["max_tokens"],
                "wait": self.tokenizer.convert_tokens_to_ids("<wait>"),
                "speak": self.tokenizer.convert_tokens_to_ids("<speak>"),
                "eos": self.eos,
            },
        }
        state.fragment, state.expected = fragment, fragment.expected_token_ids
        prompt = fragment.prompt
        state.request_id = request_id
        state.busy, state.intent_done = True, False
        state.history_cursor, state.last_frames = len(history), rgb
        self.data_plane.bind_state(request_id, state)
        return DuplexAppendPlan(prompt=prompt)

    def commit_append_plan(self, request_id):
        state = self.data_plane.states.get(request_id)
        if state is not None:
            state.context_locked = True

    def decide_output(self, **kwargs):
        return None

    def release_concurrent_turn_requests(self, *, stage_id, segment_finished, output, context, streaming_context=None):
        return stage_id == self.codec_stage_id and segment_finished

    def plan_partial_stage_output(self, orchestrator, stage_id, replica_id, output, req_state):
        if stage_id not in (self.intent_stage_id, self.realization_stage_id):
            return None
        state = self.data_plane.states.get(output.request_id)
        if state is None or not state.busy or output.request_id != state.request_id:
            # Cancelled projection or an older epoch of a reused session state.
            return PartialStageForward(output, is_final_update=True, forward=False)
        if stage_id == self.intent_stage_id:
            try:
                mm = multimodal_payload(output)
            except ValueError:
                mm = None
            if mm:
                state.connector.append_snapshot(mm, request_id=state.request_id, fence=state.fence)
            segment = req_state.streaming.segment(stage_id)
            finished = bool(output.finished) or segment.finished
            if not finished:
                return PartialStageForward(output, is_final_update=False, forward=False)
            if state.intent_done:
                raise ValueError("Duplicate Intent segment completion")
            # CUMULATIVE includes prior segments; the raw segment boundary may
            # contain only the final sampled EOS. Never use it as the body.
            generated = list(output.outputs[0].token_ids)[state.sampled_rows :]
            if not generated or generated[-1] != self.eos or not generated[:-1]:
                raise ValueError("Intent must produce a computed body followed by message end")
            body_ids = generated[:-1]
            start = len(state.ledger) + len(state.expected)
            expected = state.ledger + state.expected + body_ids
            if state.connector.computed_rows != len(expected):
                raise ValueError(f"Computed H50 ledger mismatch: {state.connector.computed_rows} vs {len(expected)}")
            state.connector.select(range(len(state.ledger), len(expected)), expected[len(state.ledger) :])
            fragment = state.fragment
            shared = state.connector.select_shared_once(fragment.shared_offsets, fragment.shared_token_ids)
            body = state.connector.select(range(start, len(expected)), body_ids)
            state.current_text = self.tokenizer.decode(body_ids, skip_special_tokens=False)
            state.ledger = expected
            state.sampled_rows += len(generated)
            from vllm_omni.diffusion.models.duo.assembly import assemble_condition
            from vllm_omni.diffusion.models.duo.condition import RealizationConditionTicket
            from vllm_omni.diffusion.models.duo.wire import condition_to_wire

            base_seed = state.generation_seed
            if base_seed is None:
                base_seed = self.options.get("seed", 42)
                seed_scope = self.options.get("noise_seed_session_id", state.session_id)
            else:
                seed_scope = "explicit"
            digest = hashlib.sha256(f"{base_seed}:{seed_scope}:{state.next_block}".encode())
            seed = int(digest.hexdigest()[:15], 16)
            final = self.options.get("finite_model_blocks") == state.next_block + 1
            condition = assemble_condition(
                RealizationConditionTicket(state.session_id, state.fence, state.next_block, state.tenant),
                reference=state.reference,
                shared=shared.hidden,
                body=body.hidden,
                shared_lengths=fragment.shared_lengths,
                seed=seed,
                final=final,
                rope=self.options.get("realization_rope", "new"),
            )
            state.intent_done = True
            child_id = f"{state.request_id}-block{state.next_block}"
            child_state = DuoChunkState(
                child_id,
                state.request_id,
                state,
                state.session_id,
                state.fence,
                state.next_block,
                state.tenant,
                state.current_text,
                final=final,
            )
            state.inflight[state.next_block] = child_id
            self.data_plane.bind_state(child_id, child_state)
            child_output = copy.copy(output)
            child_output.request_id = child_id
            child_output.custom_output = {"realization_condition": condition_to_wire(condition)}
            state.next_block += 1
            state.busy = False
            state.intent_ready.set()
            return PartialStageForward(child_output, is_final_update=True, child_request_id=child_id)
        mm = multimodal_payload(output)
        meta = mm["metadata"]
        expected = (state.session_id, state.fence, state.next_block)
        if (meta.get("session_id"), meta.get("fence"), meta.get("block")) != expected or meta.get("denoise_nfe") != 4:
            raise ValueError("Realization output identity/denoise budget mismatch")
        payload = mm.get("payload", mm)
        if meta.get("phase") != "clean_committed" or meta.get("commit_nfe") != 1:
            raise ValueError("Duo requires the clean KV update before decoding")
        if not all(k in payload for k in ("video_latent", "audio_latent")):
            raise ValueError("Duo requires both video and audio latents")
        mm["realization_codec_route"] = {
            "height": state.owner.reference.shape[2] * 16,
            "width": state.owner.reference.shape[3] * 16,
            "tenant": state.tenant,
            "final": state.final,
        }
        return PartialStageForward(output, is_final_update=True)
