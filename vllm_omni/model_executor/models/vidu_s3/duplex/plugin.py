# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 full-duplex model plugins (Avatar and Editing).

Vidu S3 is a single diffusion stage served by the AR-Diffusion engine. Each
client unit becomes one AR-Diffusion tick: a diffusion request that renders one
chunk and keeps the model's sink+window KV in a persistent session keyed by the
duplex session and epoch, so a session runs for as long as the client streams.

* Avatar: 0.5 s of 48 kHz mono ``pcm_f32le`` per tick; the portrait is the
  latest ``input_image`` conversation item when the epoch starts.
* Editing: four camera frames per tick; the latest ``input_image`` item (one or
  two images) is the reference set and is swapped in when it changes.
* The session ``instructions`` are the prompt; ``session.update`` swaps it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pybase64 as base64

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig, input_clocked
from vllm_omni.engine.duplex.contracts import (
    DIFFUSION_UNIT_EXTRA_ARGS_KEY,
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputDecision,
)
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexModelPlugin,
    DuplexModelSessionState,
    DuplexRuntimeConfigError,
    EncodeAudio,
    PcmAppendBuffer,
)
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload
from vllm_omni.model_executor.models.vidu_s3.duplex.capabilities import vidu_s3_capabilities
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    AVATAR_CHUNK_SAMPLES,
    EDITING_MAX_REFERENCE_IMAGES,
    EDITING_UNIT_FRAMES,
    SAMPLE_RATE,
)
from vllm_omni.model_executor.models.vidu_s3.duplex.data_plane import ViduS3DataPlane
from vllm_omni.model_executor.models.vidu_s3.duplex.input import ViduS3PcmAppendBuffer, ViduS3VideoAppendBuffer

if TYPE_CHECKING:
    from vllm.config import ModelConfig

PROMPT_KEY = "vidu_s3_prompt"
#: Runtime-config keys the server derives from the session fields.
PRIVATE_RUNTIME_CONFIG_KEYS = frozenset({PROMPT_KEY})
#: Prompt-config keys ``prepare_prompt_config`` adds for ``plan_append``.
REFERENCES_KEY = "vidu_s3_references"
REFERENCE_LEDGER_KEY = "vidu_s3_reference_ledger"
#: Keys of the stage prompt's ``multi_modal_data`` the Vidu S3 pipeline reads in tick mode.
TICK_AUDIO_KEY = "audio"
TICK_VIDEO_FRAMES_KEY = "vidu_s3_video_frames"
TICK_REFERENCES_KEY = "vidu_s3_reference_images"


@dataclass
class ViduS3SessionState(DefaultDuplexModelSessionState):
    """Per-session model state: the framing buffer and the reference set the stage last received."""

    audio_buffer: PcmAppendBuffer = field(default_factory=ViduS3PcmAppendBuffer)
    #: ``(tick session id, reference digest)`` of the references the stage holds.
    sent_references: tuple[str, str] | None = None

    @property
    def context_locked(self) -> bool:
        # The prompt is re-encoded at the next chunk, so instructions stay updatable all session.
        return False

    @context_locked.setter
    def context_locked(self, value: bool) -> None:
        del value


@dataclass(frozen=True, slots=True)
class _PendingReferences:
    state: ViduS3SessionState
    sent: tuple[str, str]


def prompt_text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DuplexRuntimeConfigError(
            "Vidu S3 needs the prompt in the session instructions", code="instructions_required"
        )
    return value


def latest_reference_urls(conversation: object) -> list[str]:
    """Image data URLs of the latest conversation message that carries images."""
    if not isinstance(conversation, list):
        return []
    for message in reversed(conversation):
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        urls = []
        for part in content:
            if not isinstance(part, Mapping) or part.get("type") != "image_url":
                continue
            image_url = part.get("image_url")
            url = image_url.get("url") if isinstance(image_url, Mapping) else None
            if isinstance(url, str):
                urls.append(url)
        if urls:
            return urls
    return []


def tick_session_id(fence: DuplexFence) -> str:
    """The AR-Diffusion session of one duplex epoch: a new epoch starts a fresh rollout."""
    return f"{fence.session_id}/epoch{fence.epoch}"


class ViduS3DuplexPlugin(DuplexModelPlugin):
    """Shared Vidu S3 policy; :attr:`task` is fixed by the Avatar or Editing subclass."""

    plugin_id = "vidu_s3"
    task = "avatar"
    private_runtime_config_keys = PRIVATE_RUNTIME_CONFIG_KEYS
    supports_input_clock = True
    silence_continuation_samples = AVATAR_CHUNK_SAMPLES
    silence_continuation_sample_rate_hz = SAMPLE_RATE

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self.data_plane = ViduS3DataPlane(encode_audio)
        self._pending_references: dict[str, _PendingReferences] = {}

    # ---- engine policy ----

    def configure_sampling_params(
        self,
        *,
        runtime_config: dict[str, object],
        defaults: tuple[object, ...],
    ) -> tuple[object, ...]:
        del runtime_config
        return defaults

    def prepare_prompt_config(
        self, config: dict[str, object], *, state: DuplexModelSessionState, payload: dict[str, object]
    ) -> dict[str, object]:
        del payload
        config = dict(config)
        config[REFERENCES_KEY] = latest_reference_urls(config.get("conversation"))
        config[REFERENCE_LEDGER_KEY] = state
        return config

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        del turn_seq, final, sampling_params
        if not isinstance(payload, Mapping):
            raise ValueError("Vidu S3 append payload must be a mapping")
        multi_modal: dict[str, object] = {}
        if self.task == "avatar":
            raw = decode_pcm_f32le_payload(
                payload,
                sample_rate_hz=SAMPLE_RATE,
                exact_samples=AVATAR_CHUNK_SAMPLES,
                model="Vidu S3 Avatar",
                allow_raw_bytes=True,
            )
            multi_modal[TICK_AUDIO_KEY] = (np.frombuffer(raw, dtype="<f4").copy(), SAMPLE_RATE)
        else:
            frames = payload.get("video_frames")
            if not isinstance(frames, list) or len(frames) != EDITING_UNIT_FRAMES:
                raise ValueError(f"Vidu S3 Editing unit must carry {EDITING_UNIT_FRAMES} video frames")
            multi_modal[TICK_VIDEO_FRAMES_KEY] = [base64.b64decode(frame, validate=True) for frame in frames]

        session_id = tick_session_id(fence)
        first = seq <= 1
        references = self._references_to_send(request_id, session_config, session_id=session_id, first=first)
        if references is not None:
            multi_modal[TICK_REFERENCES_KEY] = references

        prompt = str(runtime_config.get(PROMPT_KEY) or "")
        tick = ARDiffusionTickRequest(
            session_id=session_id,
            request_id=f"{request_id}-unit{seq}",
            chunk_index=seq - 1,
            prompt=prompt,
            reset=first,
        )
        return DuplexAppendPlan(
            prompt={
                "prompt": prompt,
                "multi_modal_data": multi_modal,
                DIFFUSION_UNIT_EXTRA_ARGS_KEY: tick.to_extra_args(),
            }
        )

    def _references_to_send(
        self, request_id: str, session_config: Mapping[str, object], *, session_id: str, first: bool
    ) -> list[bytes] | None:
        urls = session_config.get(REFERENCES_KEY)
        state = session_config.get(REFERENCE_LEDGER_KEY)
        urls = list(urls) if isinstance(urls, list) else []
        if first and not urls:
            what = "portrait" if self.task == "avatar" else "reference image"
            raise ValueError(f"Vidu S3 needs a {what}: send an input_image conversation item first")
        if self.task == "editing" and len(urls) > EDITING_MAX_REFERENCE_IMAGES:
            raise ValueError(f"Vidu S3 Editing takes at most {EDITING_MAX_REFERENCE_IMAGES} reference images")
        if self.task == "avatar":
            # The portrait anchors the whole rollout; a new one takes a new epoch.
            urls = urls[-1:]
            if not first:
                return None
        digest = hashlib.sha256("\n".join(urls).encode()).hexdigest()
        sent = (session_id, digest)
        if not first and isinstance(state, ViduS3SessionState) and state.sent_references == sent:
            return None
        if isinstance(state, ViduS3SessionState):
            self._pending_references[request_id] = _PendingReferences(state, sent)
        return [base64.b64decode(url.split(",", 1)[1], validate=True) for url in urls]

    def commit_append_plan(self, request_id: str) -> None:
        pending = self._pending_references.pop(request_id, None)
        if pending is not None:
            pending.state.sent_references = pending.sent

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None:
        # Every unit renders: output always comes from the data plane.
        del stage_id, final_stage_id, segment_finished, segment_token_ids, segment_output_metadata, output
        return None

    # ---- session policy ----

    def create_session_state(self) -> ViduS3SessionState:
        if self.task == "avatar":
            return ViduS3SessionState()
        return ViduS3SessionState(audio_buffer=ViduS3VideoAppendBuffer())

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return vidu_s3_capabilities(task=self.task, max_sessions=max_sessions)

    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> dict[str, object]:
        del model_config
        self.validate_client_extra_body(config.extra_body)
        if not input_clocked(config.extra_body):
            # One chunk per acknowledged unit: the client paces a model slower than realtime.
            raise DuplexRuntimeConfigError(
                'Vidu S3 sessions must be input-clocked (extra_body.clock = "input")', code="input_clock_required"
            )
        return {PROMPT_KEY: prompt_text(config.instructions)}

    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]:
        self.validate_client_extra_body(config.extra_body)
        runtime_config = deepcopy(dict(current))
        # The next tick carries the new prompt; the pipeline re-encodes it at that chunk.
        runtime_config[PROMPT_KEY] = prompt_text(config.instructions)
        return runtime_config


class ViduS3AvatarDuplexPlugin(ViduS3DuplexPlugin):
    plugin_id = "vidu_s3_avatar"
    task = "avatar"


class ViduS3EditingDuplexPlugin(ViduS3DuplexPlugin):
    plugin_id = "vidu_s3_editing"
    task = "editing"


__all__ = [
    "PRIVATE_RUNTIME_CONFIG_KEYS",
    "TICK_AUDIO_KEY",
    "TICK_REFERENCES_KEY",
    "TICK_VIDEO_FRAMES_KEY",
    "ViduS3AvatarDuplexPlugin",
    "ViduS3DuplexPlugin",
    "ViduS3EditingDuplexPlugin",
    "ViduS3SessionState",
    "latest_reference_urls",
    "tick_session_id",
]
