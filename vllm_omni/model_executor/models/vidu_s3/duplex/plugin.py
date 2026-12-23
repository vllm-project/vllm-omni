# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 full-duplex model plugins (Avatar and Editing).

Vidu S3 is a single diffusion stage served by the AR-Diffusion engine with step
execution. One streaming request renders a duplex epoch: its first unit opens
it, every later unit is an interaction on it and renders one chunk, and the
request waits at the chunk boundary until the next unit arrives. A session runs
for as long as the client streams.

* Avatar: 0.5 s of 48 kHz mono ``pcm_f32le`` per unit; the portrait is the
  latest ``input_image`` conversation item.
* Editing: one camera frame for the first unit, then four. New instructions
  or references prepare a replacement before the next one-frame prefill.

A client changes a running rollout in four ways, each with its own meaning:

* prompt update (``session.update``): new text, encoded while the rollout goes on;
* reference update (``input_image`` item): prepared first, switched at a chunk boundary;
* KV reset (``session.kv.reset``): the model history restarts in place, conditions and timeline stay;
* cancel (``response.cancel``): the rollout ends and the next input opens a new epoch.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import pybase64 as base64

from vllm_omni.diffusion.models.vidu_s3.rollout import (
    AUDIO_SAMPLE_RATE,
    AVATAR_CHUNK_SAMPLES,
    EDITING_FIRST_UNIT_FRAMES,
    EDITING_MAX_REFERENCE_IMAGES,
    EDITING_UNIT_FRAMES,
    REFERENCE_ENCODING_FAILED,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
)
from vllm_omni.diffusion.models.vidu_s3.utils import decode_image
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
    IMAGE_HISTORY_MAX_BYTES,
    IMAGE_HISTORY_MAX_ITEMS,
)
from vllm_omni.model_executor.models.vidu_s3.duplex.data_plane import ViduS3DataPlane
from vllm_omni.model_executor.models.vidu_s3.duplex.input import ViduS3PcmAppendBuffer, ViduS3VideoAppendBuffer

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig

PROMPT_KEY = "vidu_s3_prompt"
PRIVATE_RUNTIME_CONFIG_KEYS = frozenset({PROMPT_KEY})
STATE_KEY = "vidu_s3_state"


@dataclass(frozen=True, slots=True)
class SentConditions:
    """The prompt and reference set one rollout holds on the stage."""

    rollout: str
    prompt: str
    references: str


@dataclass
class ViduS3SessionState(DefaultDuplexModelSessionState):
    """Per-session model state: the framing buffer and the conditions of the running rollout."""

    audio_buffer: PcmAppendBuffer = field(default_factory=ViduS3PcmAppendBuffer)
    #: Conditions the stage last received, and the ones it renders with.
    sent: SentConditions | None = None
    active: SentConditions | None = None
    revision: int = 0
    #: Editing: the replacement being prepared. Only the latest one counts.
    preparing_revision: int | None = None
    #: Avatar: portrait changes and KV resets advance revision independently of the prompt.
    prompt_revision: int | None = None
    #: Avatar: portraits by revision that the stage has not answered yet.
    portrait_updates: dict[int, str] = field(default_factory=dict)
    #: Digests of reference sets the stage could not use. They stay in the history but are not sent again.
    refused_references: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _PendingConditions:
    """What a submitted unit changes once the stage took it."""

    state: ViduS3SessionState
    sent: SentConditions
    #: The unit opens a history on ``sent``: they are the active conditions from here on.
    activates: bool = False
    #: Set on a control unit that updates the prompt or the references of a running rollout.
    revision: int | None = None


def prompt_text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DuplexRuntimeConfigError(
            "Vidu S3 needs the prompt in the session instructions", code="instructions_required"
        )
    return value


def reference_sets(conversation: object) -> Iterator[list[str]]:
    """Image data URLs of each user message that carries images, latest message first."""
    if not isinstance(conversation, list):
        return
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
            yield urls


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
    uses_diffusion_stream = True
    prepares_conditions = True
    silence_continuation_samples = AVATAR_CHUNK_SAMPLES
    silence_continuation_sample_rate_hz = AUDIO_SAMPLE_RATE

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self.data_plane: ViduS3DataPlane = ViduS3DataPlane(encode_audio)
        self._pending_conditions: dict[str, _PendingConditions] = {}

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
        head: dict[str, int] = {}
        if self.task == "avatar":
            raw = decode_pcm_f32le_payload(
                payload,
                sample_rate_hz=AUDIO_SAMPLE_RATE,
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
            head = payload.get("head") or {}
            unit[UNIT_VIDEO_FRAMES_KEY] = [base64.b64decode(frame, validate=True) for frame in frames]

        state = session_config.get(STATE_KEY)
        assert isinstance(state, ViduS3SessionState)
        prompt: dict[str, object] = {"multi_modal_data": {UNIT_KEY: unit}}
        previous = self._rollout_conditions(state, fence)
        if previous is not None:
            unit.update(head)
            if "switch_revision" in head:
                self._pending_conditions[request_id] = _PendingConditions(state, previous, activates=True)
            return DuplexAppendPlan(prompt=prompt)
        if seq <= 1:
            urls = self._reference_urls(state, session_config)
            unit[UNIT_REFERENCES_KEY] = [base64.b64decode(url.split(",", 1)[1], validate=True) for url in urls]
            sent = SentConditions(rollout_id(fence), str(runtime_config[PROMPT_KEY]), reference_digest(urls))
        else:
            raise ValueError("Vidu S3 needs an opening unit before continuing a rollout")
        prompt["prompt"] = sent.prompt
        self._pending_conditions[request_id] = _PendingConditions(state, sent, activates=True)
        return DuplexAppendPlan(prompt=prompt)

    def _latest_references(self, state: ViduS3SessionState, conversation: object) -> list[str]:
        """The latest reference set in the history that the stage has not refused."""
        for urls in reference_sets(conversation):
            urls = self._used_references(urls)
            if reference_digest(urls) not in state.refused_references:
                return urls
        return []

    def _used_references(self, urls: Sequence[str]) -> list[str]:
        """The images of one message that the task renders with: Avatar takes a single portrait."""
        return list(urls[-1:] if self.task == "avatar" else urls)

    def _reference_urls(self, state: ViduS3SessionState, session_config: Mapping[str, object]) -> list[str]:
        urls = self._latest_references(state, session_config.get("conversation"))
        if not urls:
            what = "portrait" if self.task == "avatar" else "reference image"
            raise ValueError(f"Vidu S3 needs a {what}: send an input_image conversation item first")
        return urls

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
        return

    def restart_input(self, state: DuplexModelSessionState) -> bool:
        assert isinstance(state, ViduS3SessionState)
        state.active = None
        state.preparing_revision = None
        state.prompt_revision = None
        state.portrait_updates.clear()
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
        references_updated: bool,
    ) -> dict[str, object] | None:
        assert isinstance(state, ViduS3SessionState)
        sent = self._rollout_conditions(state, fence)
        if references_updated:
            # Sending a refused set again asks to try it again.
            newest = next(reference_sets(conversation), [])
            state.refused_references.discard(reference_digest(self._used_references(newest)))
        urls = self._latest_references(state, conversation)
        if sent is None and (not urls or self.task == "editing"):
            return None
        prompt_now = prompt_text(instructions)
        digest = reference_digest(urls)
        if sent is not None and self.task == "avatar":
            # A new prompt never moves the portrait, not even when its item was
            # deleted since, and a new portrait never moves the prompt.
            if references_updated:
                prompt_now = sent.prompt
            else:
                digest = sent.references
        elif sent is not None and not urls:
            digest = sent.references
        next_conditions = SentConditions(rollout_id(fence), prompt_now, digest)
        if sent == next_conditions and (
            references_updated or not self.data_plane.prompt_failed(request_id, state.prompt_revision)
        ):
            return None
        state.revision += 1
        unit: dict[str, object] = {"prepare": next_conditions.prompt, "revision": state.revision}
        baseline = state.active if self.task == "editing" else sent
        if baseline is None or baseline.references != next_conditions.references:
            unit[UNIT_REFERENCES_KEY] = [base64.b64decode(url.split(",", 1)[1], validate=True) for url in urls]
        prompt: dict[str, object] = {"multi_modal_data": {UNIT_KEY: unit}}
        if sent is None:
            prompt["prompt"] = next_conditions.prompt
            self._pending_conditions[request_id] = _PendingConditions(state, next_conditions, activates=True)
        else:
            self._pending_conditions[request_id] = _PendingConditions(state, next_conditions, revision=state.revision)
        return prompt

    def plan_kv_reset(self, *, state: DuplexModelSessionState, fence: DuplexFence) -> dict[str, object] | None:
        assert isinstance(state, ViduS3SessionState)
        if self._rollout_conditions(state, fence) is None:
            raise DuplexRuntimeConfigError(
                "session.kv.reset needs a running rollout; this session has not opened one",
                code="kv_reset_unavailable",
            )
        state.revision += 1
        if isinstance(state.audio_buffer, ViduS3VideoAppendBuffer):
            # An Editing history opens on a camera frame, so the next one carries the reset.
            state.audio_buffer.open_head("reset_kv", state.revision)
            return None
        return {"multi_modal_data": {UNIT_KEY: {"prepare": "", "reset_kv": state.revision}}}

    def validate_image_item(
        self, *, state: DuplexModelSessionState, fence: DuplexFence, image_urls: Sequence[str]
    ) -> None:
        del state, fence
        if self.task == "editing" and len(image_urls) > EDITING_MAX_REFERENCE_IMAGES:
            raise DuplexRuntimeConfigError(
                f"Vidu S3 Editing takes at most {EDITING_MAX_REFERENCE_IMAGES} reference images",
                code="invalid_image",
            )
        # Only the image header was checked so far. One that cannot be decoded must not enter
        # the history: every later rollout and Editing update would pick it up from there.
        for url in image_urls:
            try:
                decode_image(base64.b64decode(url.split(",", 1)[1], validate=True))
            except ValueError as exc:
                raise DuplexRuntimeConfigError(str(exc), code="invalid_image") from exc

    def commit_append_plan(self, request_id: str) -> None:
        pending = self._pending_conditions.pop(request_id, None)
        if pending is None:
            return
        state = pending.state
        previous = state.sent
        state.sent = pending.sent
        if pending.activates:
            state.active = pending.sent
        if pending.revision is None:
            return
        if isinstance(state.audio_buffer, ViduS3VideoAppendBuffer):
            state.preparing_revision = pending.revision
            state.audio_buffer.cancel_head("switch_revision")
        elif previous is None or previous.references != pending.sent.references:
            state.portrait_updates[pending.revision] = pending.sent.references
        else:
            state.prompt_revision = pending.revision

    def on_condition_result(self, state: DuplexModelSessionState, result: dict) -> bool:
        assert isinstance(state, ViduS3SessionState)
        revision = result.get("revision")
        if not isinstance(revision, int):
            return False
        ready = bool(result.get("ready"))
        references_refused = result.get("reason") == REFERENCE_ENCODING_FAILED
        if isinstance(state.audio_buffer, ViduS3VideoAppendBuffer):
            if revision != state.preparing_revision:
                return False
            state.preparing_revision = None
            if ready:
                state.audio_buffer.open_head("switch_revision", revision)
                return True
            if references_refused and state.sent is not None:
                state.refused_references.add(state.sent.references)
            state.sent = state.active
            return False
        portrait = state.portrait_updates.pop(revision, None)
        if portrait is None or state.active is None or state.sent is None:
            return False
        if references_refused:
            state.refused_references.add(portrait)
        if ready:
            state.active = replace(state.active, references=portrait)
        elif not state.portrait_updates:
            # The rollout kept its portrait, so sending the refused one again is a new update.
            state.sent = replace(state.sent, references=state.active.references)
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
        del stage_id, final_stage_id, segment_finished, segment_token_ids, segment_output_metadata, output
        return None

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
    "reference_sets",
    "rollout_id",
]
