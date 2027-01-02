# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""/v1/realtime on Sophon-Realtime v2: a native full-duplex session per connection.

The client streams the user's side with ``input_audio_buffer.append`` (PCM16 at the session's input rate, 24 kHz
unless ``session.audio.input.format.rate`` says otherwise) and never commits: the session itself decides when the
user has finished, answers with 24 kHz PCM16 audio and its text, and stops when the user talks over it.

Client events: ``session.update`` (``instructions``, ``tools``, ``voice``, ``output_modalities``, the input rate,
and per-session engine options in ``extra_body.engine``), ``input_audio_buffer.append`` / ``.clear``,
``input_image_buffer.append`` (``image``: base64 JPEG or PNG, shown with what the user says within 10 s),
``conversation.item.create`` with a ``function_call_output`` item (the answer to a call), ``session.say``
(``text``, said verbatim after the reply that is speaking) and ``response.cancel``. The names used by SGLang-Omni's
realtime endpoint (``sglang.say``, ``sglang.input_image.append``, ``session.sglang``) are accepted too, so one
client works with both servers.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pybase64 as base64
from starlette.websockets import WebSocket
from vllm.entrypoints.speech_to_text.realtime.connection import RealtimeConnection

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import INPUT_SAMPLE_RATE_HZ, EngineBrain
from vllm_omni.model_executor.models.sophon_realtime_v2.options import SophonV2Options
from vllm_omni.model_executor.models.sophon_realtime_v2.prompts import SophonV2Prompts
from vllm_omni.model_executor.models.sophon_realtime_v2.session import SophonV2Session
from vllm_omni.model_executor.models.sophon_realtime_v2.talker import TalkerPrompts
from vllm_omni.utils.audio_resample import StreamingAudioResampler

logger = logging.getLogger(__name__)

DEFAULT_INPUT_RATE_HZ = 24000
INPUT_RATES_HZ = (8000, 16000, 24000, 48000)
# SGLang-Omni's names for the same client events
ALIASES = {"sglang.say": "session.say", "sglang.input_image.append": "input_image_buffer.append"}
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def deployment_options(engine: Any) -> SophonV2Options:
    """The deployment's own options, duplex_session.model_custom_options in the deploy config, over the defaults: a
    name that is not an option, or a value out of range, raises."""
    session_config = getattr(engine, "duplex_session_config", None) or getattr(
        getattr(engine, "engine", None), "duplex_session_config", None
    )
    return SophonV2Options().with_custom(dict(getattr(session_config, "model_custom_options", None) or {}))


def handler(chat: Any) -> type[SophonRealtimeV2Connection]:
    """The realtime handler of this pipeline (PipelineConfig.realtime_handler), for the API server's startup. The
    deployment is checked here, so a server that cannot serve stops before it accepts a connection: it needs the
    thinker and the talker, and its options must be valid."""
    engine = chat.engine_client
    stages = getattr(engine, "stage_configs", None) or ()
    if len(stages) < 2:
        raise ValueError("sophon_realtime_v2: /v1/realtime needs the thinker and the talker stages of the pipeline")
    deployment_options(engine)
    return SophonRealtimeV2Connection


class Deployment:
    """What every session of this server shares: the brain, the prompts and the defaults."""

    def __init__(self, engine: Any) -> None:
        from transformers import AutoTokenizer

        configs = getattr(engine, "stage_vllm_configs", None) or engine.engine.stage_vllm_configs
        thinker, talker = configs[0].model_config, configs[1].model_config
        self.brain = EngineBrain(
            engine,
            AutoTokenizer.from_pretrained(thinker.tokenizer, trust_remote_code=thinker.trust_remote_code),
            TalkerPrompts(
                AutoTokenizer.from_pretrained(talker.tokenizer, trust_remote_code=True, padding_side="left"),
                talker.hf_config.talker_config,
            ),
        )
        # The package root: the talker's parent folder holds prompts/
        root = Path(talker.model).parent
        self.prompts = SophonV2Prompts.load(str(root))
        self.options = deployment_options(engine)
        self.options.voice = self.brain.talker.voice(self.options.voice, self.options.voice)


@lru_cache(maxsize=1)
def deployment_of(engine: Any) -> Deployment:
    return Deployment(engine)


def mapping(value: object) -> Mapping[str, Any]:
    """A field a client sent as an object, or an empty one when it sent something else."""
    return value if isinstance(value, Mapping) else {}


def cancelled_response(event: Mapping[str, Any]) -> str | None:
    """The response a response.cancel names; None, whatever is active, only when it names none. An empty or non-text
    id names no response and is a client error: it must not stop what is playing."""
    response_id = event.get("response_id")
    if response_id is None:
        return None
    if not isinstance(response_id, str) or not response_id:
        raise ValueError("response_id must be a non-empty string")
    return response_id


def decode_image(value: object) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("image must be base64 text or a data URL")
    if value.startswith("data:"):
        header, comma, value = value.partition(",")
        if not comma:
            raise ValueError("an image data URL needs a comma before its data")
    data = base64.b64decode(value, validate=True)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image is too large")
    return data


class SophonRealtimeV2Connection(RealtimeConnection):
    def __init__(self, websocket: WebSocket, serving: Any) -> None:
        super().__init__(websocket, serving)
        deployment = deployment_of(serving.engine_client)
        self.session = SophonV2Session(deployment.brain, deployment.options, deployment.prompts, self.send_json)
        self.voices = deployment.brain.talker
        self.input_rate = DEFAULT_INPUT_RATE_HZ
        self.resampler: StreamingAudioResampler | None = None
        self.send_lock = asyncio.Lock()
        self.config: dict[str, Any] = {
            "id": self.connection_id,
            "type": "realtime",
            "object": "realtime.session",
            "model": websocket.query_params.get("model"),
            "output_modalities": ["audio", "text"],
            "voice": self.session.voice,
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": self.input_rate}, "turn_detection": None},
                "output": {"format": {"type": "audio/pcm", "rate": 24000}},
            },
        }

    async def send(self, event: Any) -> None:
        if getattr(event, "type", None) == "session.created":
            await self.send_json({"type": "session.created", "session": self.config})
        else:
            await super().send(event)

    async def send_json(self, payload: dict[str, Any]) -> None:
        if not self._is_connected:
            return
        try:
            async with self.send_lock:
                await self.websocket.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:
            self._is_connected = False

    async def send_error(self, message: str, code: str | None = None) -> None:
        await self.send_json(
            {"type": "error", "error": {"type": "invalid_request_error", "code": code, "message": message}}
        )

    async def handle_event(self, event: dict) -> None:
        try:
            await self.carry_out(event)
        except ValueError as error:
            # A client mistake: the client hears about it, and the session goes on.
            await self.send_error(str(error), "invalid_request")

    async def carry_out(self, event: dict) -> None:
        if not isinstance(event, dict):
            raise ValueError("a realtime event must be an object")
        kind = ALIASES.get(str(event.get("type")), event.get("type"))
        if kind == "input_audio_buffer.append":
            await self.hear(event.get("audio"))
        elif kind == "session.update":
            values = event.get("session") or {}
            if not isinstance(values, Mapping):
                raise ValueError("session.update needs a session object")
            self.update(values)
            await self.send_json({"type": "session.updated", "session": self.config})
        elif kind == "input_image_buffer.append":
            self.session.show(decode_image(event.get("image")))
        elif kind == "input_image_buffer.clear":
            self.session.image = None
        elif kind == "input_audio_buffer.clear":
            await self.session.clear()
            # The resampler's history is audio that was cleared too.
            self.resampler = None
            await self.send_json({"type": "input_audio_buffer.cleared"})
        elif kind == "conversation.item.create":
            item = mapping(event.get("item"))
            if item.get("type") != "function_call_output":
                raise ValueError("this session takes only function_call_output items")
            await self.session.answer_call(str(item.get("call_id")), str(item.get("output") or ""))
        elif kind == "session.say":
            await self.session.say(str(event.get("text") or ""))
        elif kind == "response.cancel":
            await self.session.cancel(cancelled_response(event))
        elif kind in ("input_audio_buffer.commit", "response.create"):
            # The session takes the turn itself; a commit or a response request changes nothing.
            pass
        else:
            raise ValueError(f"unsupported event type: {event.get('type')!r}")

    async def hear(self, audio: object) -> None:
        if not isinstance(audio, str):
            raise ValueError("input_audio_buffer.append needs base64 audio")
        pcm = base64.b64decode(audio, validate=True)
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        if self.input_rate != INPUT_SAMPLE_RATE_HZ:
            if self.resampler is None:
                self.resampler = StreamingAudioResampler(self.input_rate, INPUT_SAMPLE_RATE_HZ)
            samples = self.resampler.process(samples)
        await self.session.hear(samples)

    def update(self, values: Mapping[str, Any]) -> None:
        """Applies a session.update; the session's own engine options come in extra_body (or sglang) as engine. The
        whole update is read and checked first: one that is refused changes nothing."""
        extra = values.get("extra_body") or values.get("sglang") or {}
        extra = extra if isinstance(extra, Mapping) else {}
        audio = mapping(values.get("audio"))
        rate = mapping(mapping(audio.get("input")).get("format")).get("rate")
        if rate is not None and (isinstance(rate, bool) or rate not in INPUT_RATES_HZ):
            raise ValueError(f"input rate must be one of {INPUT_RATES_HZ}")
        tools = values.get("tools")
        if tools is not None and not (isinstance(tools, list) and all(isinstance(tool, Mapping) for tool in tools)):
            raise ValueError("tools must be a list of tool objects")
        voice = extra.get("voice") or values.get("voice") or mapping(audio.get("output")).get("voice")
        voice = self.voices.voice(voice, self.session.voice) if isinstance(voice, str) and voice else None
        modalities = values.get("output_modalities")
        modalities = list(modalities) if isinstance(modalities, list) else None
        instructions = values.get("instructions")
        # Nothing below refuses: the update takes effect as a whole.
        if rate is not None:
            if rate != self.input_rate:
                self.input_rate, self.resampler = int(rate), None
            self.config["audio"]["input"]["format"]["rate"] = self.input_rate
        if voice is not None:
            self.config["voice"] = voice
        if modalities is not None:
            self.config["output_modalities"] = modalities
        self.session.configure(
            instructions=str(instructions) if isinstance(instructions, str) else None,
            voice=voice,
            tools=tools,
            engine=extra.get("engine"),
            output_modalities=modalities,
        )

    async def cleanup(self) -> None:
        self._is_connected = False
        await self.session.close()
        await super().cleanup()
