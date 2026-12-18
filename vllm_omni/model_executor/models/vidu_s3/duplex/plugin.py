# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 full-duplex model plugins (Avatar and Editing).

Vidu S3 is a single diffusion stage served by the AR-Diffusion engine with step
execution. One streaming request renders a duplex epoch: its first unit opens
it, every later unit is an interaction on it and renders one chunk, and the
request waits at the chunk boundary until the next unit arrives. A session runs
for as long as the client streams.

* Avatar: 0.5 s of 48 kHz mono ``pcm_f32le`` per unit; the portrait is the
  latest ``input_image`` conversation item when the epoch starts, and another
  one is refused until the epoch ends.
* Editing: one camera frame for the first unit, then four. New instructions
  or references prepare a replacement before the next one-frame prefill.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pybase64 as base64

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig, input_clocked
from vllm_omni.engine.duplex.contracts import (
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
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload
from vllm_omni.model_executor.models.vidu_s3.duplex.capabilities import vidu_s3_capabilities
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    AVATAR_CHUNK_SAMPLES,
    EDITING_FIRST_UNIT_FRAMES,
    EDITING_MAX_REFERENCE_IMAGES,
    EDITING_UNIT_FRAMES,
    IMAGE_HISTORY_MAX_BYTES,
    IMAGE_HISTORY_MAX_ITEMS,
    SAMPLE_RATE,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
)
from vllm_omni.model_executor.models.vidu_s3.duplex.data_plane import ViduS3DataPlane
from vllm_omni.model_executor.models.vidu_s3.duplex.input import ViduS3PcmAppendBuffer, ViduS3VideoAppendBuffer

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig

PROMPT_KEY = "vidu_s3_prompt"
#: Runtime-config keys the server derives from the session fields.
PRIVATE_RUNTIME_CONFIG_KEYS = frozenset({PROMPT_KEY})
#: Prompt-config keys ``prepare_prompt_config`` adds for ``plan_append``.
STATE_KEY = "vidu_s3_state"


@dataclass(frozen=True, slots=True)
class SentConditions:
    """The prompt and reference set one rollout holds on the stage."""

    rollout: str
    prompt: str
    references: str


@dataclass
class ViduS3SessionState(DefaultDuplexModelSessionState):
    """Per-session model state: the framing buffer and the conditions the stage last received."""

    audio_buffer: PcmAppendBuffer = field(default_factory=ViduS3PcmAppendBuffer)
    sent: SentConditions | None = None
    revision: int = 0
    has_media: bool = False
    active: SentConditions | None = None
    preparing_revision: int | None = None


@dataclass(frozen=True, slots=True)
class _PendingConditions:
    state: ViduS3SessionState
    sent: SentConditions
    control: bool = False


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


def reference_digest(urls: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(urls).encode()).hexdigest()


def rollout_id(fence: DuplexFence) -> str:
    """The rollout of one duplex epoch: a new epoch starts a fresh one."""
    return f"{fence.session_id}/epoch{fence.epoch}"


class ViduS3DuplexPlugin(DuplexModelPlugin):
    """Shared Vidu S3 policy; :attr:`task` is fixed by the Avatar or Editing subclass."""

    plugin_id = "vidu_s3"
    task = "avatar"
    private_runtime_config_keys = PRIVATE_RUNTIME_CONFIG_KEYS
    supports_input_clock = True
    prepares_conditions = True
    silence_continuation_samples = AVATAR_CHUNK_SAMPLES
    silence_continuation_sample_rate_hz = SAMPLE_RATE

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self.data_plane = ViduS3DataPlane(encode_audio)
        self._pending_conditions: dict[str, _PendingConditions] = {}

    # ---- engine policy ----

    def configure_server(self, runtime_config: DuplexSessionRuntimeConfig) -> None:
        super().configure_server(runtime_config)
        # A replica runs one rollout: a second session on it would wait for the first to end.
        # least_sessions is the only policy that keeps sessions on separate replicas.
        if runtime_config.max_sessions > 1 and runtime_config.replica_policy != "least_sessions":
            raise DuplexRuntimeConfigError(
                "A Vidu S3 replica serves one duplex session: set max_sessions to 1, or add replicas and set "
                "replica_policy: least_sessions with max_sessions_per_replica: 1"
            )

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
        config[STATE_KEY] = state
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
        unit: dict[str, object] = {}
        switching = False
        if self.task == "avatar":
            raw = decode_pcm_f32le_payload(
                payload,
                sample_rate_hz=SAMPLE_RATE,
                exact_samples=AVATAR_CHUNK_SAMPLES,
                model="Vidu S3 Avatar",
                allow_raw_bytes=True,
            )
            unit[UNIT_AUDIO_KEY] = np.frombuffer(raw, dtype="<f4").copy()
        else:
            frames = payload.get("video_frames")
            allowed = (EDITING_FIRST_UNIT_FRAMES,) if seq <= 1 else (EDITING_FIRST_UNIT_FRAMES, EDITING_UNIT_FRAMES)
            if not isinstance(frames, list) or len(frames) not in allowed:
                raise ValueError(f"Vidu S3 Editing unit {seq} must carry {allowed[0]} video frames")
            switching = seq > 1 and len(frames) == EDITING_FIRST_UNIT_FRAMES
            unit[UNIT_VIDEO_FRAMES_KEY] = [base64.b64decode(frame, validate=True) for frame in frames]

        state = session_config.get(STATE_KEY)
        assert isinstance(state, ViduS3SessionState)
        prompt: dict[str, object] = {"multi_modal_data": {UNIT_KEY: unit}}
        previous = self._rollout_conditions(state, fence)
        if previous is not None:
            if switching:
                unit["switch_revision"] = state.revision
            if switching or not state.has_media:
                self._pending_conditions[request_id] = _PendingConditions(state, previous)
            return DuplexAppendPlan(prompt=prompt)
        if seq <= 1:
            urls = self._reference_urls(session_config)
            unit[UNIT_REFERENCES_KEY] = [base64.b64decode(url.split(",", 1)[1], validate=True) for url in urls]
            sent = SentConditions(rollout_id(fence), str(runtime_config[PROMPT_KEY]), reference_digest(urls))
        else:
            raise ValueError("Vidu S3 needs an opening unit before continuing a rollout")
        prompt["prompt"] = sent.prompt
        self._pending_conditions[request_id] = _PendingConditions(state, sent)
        return DuplexAppendPlan(prompt=prompt)

    def _reference_urls(self, session_config: Mapping[str, object]) -> list[str]:
        urls = latest_reference_urls(session_config.get("conversation"))
        if not urls:
            what = "portrait" if self.task == "avatar" else "reference image"
            raise ValueError(f"Vidu S3 needs a {what}: send an input_image conversation item first")
        return urls[-1:] if self.task == "avatar" else urls

    def image_history_limits(self) -> tuple[int, int]:
        return IMAGE_HISTORY_MAX_ITEMS, IMAGE_HISTORY_MAX_BYTES

    def _rollout_conditions(self, state: DuplexModelSessionState, fence: DuplexFence) -> SentConditions | None:
        assert isinstance(state, ViduS3SessionState)
        rollout = rollout_id(fence)
        # The opening unit may still be on its way to the stage.
        for pending in reversed(self._pending_conditions.values()):
            if pending.state is state and pending.sent.rollout == rollout:
                return pending.sent
        return state.sent if state.sent is not None and state.sent.rollout == rollout else None

    def validate_instructions_update(self, *, state: DuplexModelSessionState, fence: DuplexFence) -> None:
        # Both variants accept instructions while the stage request is active.
        return

    def restart_input(self, state: DuplexModelSessionState) -> bool:
        assert isinstance(state, ViduS3SessionState)
        state.has_media = False
        state.active = None
        state.preparing_revision = None
        if isinstance(state.audio_buffer, ViduS3VideoAppendBuffer):
            state.audio_buffer.restart()
            return True
        return False

    def plan_condition_update(
        self,
        *,
        state: DuplexModelSessionState,
        fence: DuplexFence,
        instructions: str | None,
        conversation: list,
        request_id: str,
    ) -> dict[str, object] | None:
        assert isinstance(state, ViduS3SessionState)
        sent = self._rollout_conditions(state, fence)
        urls = latest_reference_urls(conversation)
        if sent is None and (not urls or self.task == "editing"):
            return None
        if self.task == "avatar":
            urls = urls[-1:]
        digest = reference_digest(urls)
        if sent is not None and (not urls or (self.task == "avatar" and state.has_media)):
            # Deleting history cannot change the portrait already bound to KV.
            digest = sent.references
        next_conditions = SentConditions(rollout_id(fence), prompt_text(instructions), digest)
        if sent == next_conditions:
            return None
        state.revision += 1
        unit: dict[str, object] = {"prepare": next_conditions.prompt, "revision": state.revision}
        baseline = state.active if self.task == "editing" else sent
        if baseline is None or baseline.references != next_conditions.references:
            unit[UNIT_REFERENCES_KEY] = [base64.b64decode(url.split(",", 1)[1], validate=True) for url in urls]
        prompt: dict[str, object] = {"multi_modal_data": {UNIT_KEY: unit}}
        if sent is None:
            prompt["prompt"] = next_conditions.prompt
        self._pending_conditions[request_id] = _PendingConditions(state, next_conditions, control=True)
        return prompt

    def validate_image_item(
        self, *, state: DuplexModelSessionState, fence: DuplexFence, image_urls: Sequence[str]
    ) -> None:
        assert isinstance(state, ViduS3SessionState)
        if self.task == "editing" and len(image_urls) > EDITING_MAX_REFERENCE_IMAGES:
            raise DuplexRuntimeConfigError(
                f"Vidu S3 Editing takes at most {EDITING_MAX_REFERENCE_IMAGES} reference images",
                code="invalid_image",
            )
        sent = self._rollout_conditions(state, fence)
        urls = image_urls[-1:] if self.task == "avatar" else image_urls
        if self.task == "editing" or not state.has_media or sent is None or sent.references == reference_digest(urls):
            return
        raise DuplexRuntimeConfigError(
            "The Vidu S3 Avatar portrait is fixed once speech was sent; cancel the response to change it",
            code="portrait_locked",
        )

    def commit_append_plan(self, request_id: str) -> None:
        pending = self._pending_conditions.pop(request_id, None)
        if pending is not None:
            pending.state.sent = pending.sent
            if not pending.control:
                pending.state.has_media = True
                pending.state.active = pending.sent
            elif isinstance(pending.state.audio_buffer, ViduS3VideoAppendBuffer):
                pending.state.preparing_revision = pending.state.revision
                pending.state.audio_buffer.cancel_switch()

    def on_condition_result(self, state: DuplexModelSessionState, result: dict) -> bool:
        assert isinstance(state, ViduS3SessionState)
        if (
            state.preparing_revision is None
            or result.get("revision") != state.preparing_revision
            or not isinstance(state.audio_buffer, ViduS3VideoAppendBuffer)
        ):
            return False
        state.preparing_revision = None
        if result.get("ready"):
            state.audio_buffer.switch()
            return True
        state.sent = state.active
        return False

    def rollback_append_plan(self, request_id: str) -> None:
        self._pending_conditions.pop(request_id, None)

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
        runtime_config[PROMPT_KEY] = prompt_text(config.instructions)
        return runtime_config


class ViduS3AvatarDuplexPlugin(ViduS3DuplexPlugin):
    plugin_id = "vidu_s3_avatar"
    task = "avatar"
    drain_audio_on_close = True


class ViduS3EditingDuplexPlugin(ViduS3DuplexPlugin):
    plugin_id = "vidu_s3_editing"
    task = "editing"


__all__ = [
    "PRIVATE_RUNTIME_CONFIG_KEYS",
    "ViduS3AvatarDuplexPlugin",
    "ViduS3DuplexPlugin",
    "ViduS3EditingDuplexPlugin",
    "ViduS3SessionState",
    "latest_reference_urls",
    "rollout_id",
]
