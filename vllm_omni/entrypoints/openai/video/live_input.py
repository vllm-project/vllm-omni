# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Live-input sessions of ``/v1/realtime/video``: who takes them, and their ``session.input.*`` messages."""

import asyncio
from collections.abc import Mapping
from typing import Any

from PIL import Image, ImageOps

from vllm_omni.diffusion.interaction.live_input import LiveInput
from vllm_omni.entrypoints.openai.image_api_utils import encode_png_uncompressed
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
from vllm_omni.entrypoints.openai.video.proxy_ingress import live_diffusion_stage
from vllm_omni.entrypoints.openai.video_api_utils import _decode_image_bytes
from vllm_omni.entrypoints.websocket import WebSocketTransport
from vllm_omni.inputs.data import OmniInteractionPrompt
from vllm_omni.model_extras import get_live_input_resolver

LIVE_INPUT_PARAM = "live_input"
INPUT_MESSAGE_PREFIX = "session.input."
_MAX_REFERENCE_FRAMES = 8
# Media that a live session takes from session.input.* only.
_START_MEDIA_PARAMS = ("image_path", "audio_path", "audio_base64", "video_path", "reference_image_paths")


def live_input_class(engine_client: object, stage_configs: list[object] | None) -> type[LiveInput] | None:
    """Return how the served diffusion stage takes live input, or ``None`` when it does not."""
    stage = live_diffusion_stage(engine_client, stage_configs)
    resolver = get_live_input_resolver(stage.architecture)
    if resolver is None or not stage.option("streaming_output") or not stage.option("step_execution"):
        return None
    model_config = stage.option("model_config")
    if not isinstance(model_config, Mapping):
        return None
    return resolver(model_config)


def validate_live_start(request: VideoGenerationRequest, live_input: type[LiveInput]) -> str | None:
    """Return why ``session.start`` cannot open a live session, if it cannot."""
    video_params = request.resolve_video_params()
    if video_params.num_frames is not None:
        return "live_input sessions follow their input and do not accept num_frames"
    if request.streaming_buffer_seconds is not None:
        return "live_input sessions follow their input and do not accept playback pacing"
    if video_params.fps not in (None, live_input.fps):
        return f"live_input sessions run at {live_input.fps} FPS"
    extra_params = request.extra_params or {}
    for name in _START_MEDIA_PARAMS:
        if name in extra_params:
            return f"live_input sessions do not accept {name}; use image_reference and session.input.* messages"
    return None


async def handle_input_message(
    websocket: WebSocketTransport,
    message: Mapping[str, Any],
    live: LiveInput,
    *,
    timeout: float,
    interaction_event_ids: set[str] | None = None,
    max_interaction_history: int = 4096,
    chunk_gate: asyncio.Lock | None = None,
) -> dict[str, object]:
    """Apply one ``session.input.*`` message and return its reply; ``ValueError`` rejects it."""
    kind = message["type"].removeprefix(INPUT_MESSAGE_PREFIX)
    # Read the binary frames first: a rejected header must not leave them
    # behind as the next control messages.
    num_binary = 0
    if kind == "append":
        num_binary = 1
    elif kind == "reference":
        num_binary = message.get("images", 1)
        if type(num_binary) is not int or not 1 <= num_binary <= _MAX_REFERENCE_FRAMES:
            raise ValueError("images must be the number of binary frames that follow")
    data = [await asyncio.wait_for(websocket.receive_bytes(), timeout=timeout) for _ in range(num_binary)]

    event_id = message.get("event_id")
    if event_id is not None and not (isinstance(event_id, str) and 0 < len(event_id) <= 128):
        raise ValueError("event_id must be a non-empty string of at most 128 characters")
    if kind == "reference" and num_binary > live.max_references:
        raise ValueError(f"this deployment takes at most {live.max_references} reference images")
    if kind in ("reference", "reset"):
        required_id = _required_event_id(kind, event_id)
        if interaction_event_ids is not None:
            if required_id in interaction_event_ids:
                raise ValueError("event_id_conflict")
            if len(interaction_event_ids) >= max_interaction_history:
                raise ValueError("interaction history is full; start a new session")

    if kind == "append":
        reply = await live.append(data[0])
    elif kind == "commit":
        reply = live.commit()
    elif kind == "clear":
        if chunk_gate is not None:
            async with chunk_gate:
                reply = live.clear()
        else:
            reply = live.clear()
    elif kind == "cancel":
        live.abort_rollout()
        if chunk_gate is not None:
            async with chunk_gate:
                reply = live.cancel()
        else:
            reply = live.cancel()
    elif kind == "reference":
        required_id = _required_event_id(kind, event_id)
        # Preparing images is slow, and the messages behind them wait for it.
        live.require_room_for_update()
        references = await asyncio.to_thread(_decode_references, live, data)
        reply = live.set_references(required_id, references)
        if interaction_event_ids is not None:
            interaction_event_ids.add(required_id)
    elif kind == "reset":
        required_id = _required_event_id(kind, event_id)
        if chunk_gate is not None:
            async with chunk_gate:
                reply = live.reset(required_id)
        else:
            reply = live.reset(required_id)
        if interaction_event_ids is not None:
            interaction_event_ids.add(required_id)
    elif kind == "finish":
        reply = live.finish()
    else:
        raise ValueError(f"Unknown message type: {message['type']}")
    if event_id is not None:
        reply["event_id"] = event_id
    return reply


def _required_event_id(kind: str, event_id: str | None) -> str:
    if event_id is None:
        raise ValueError(f"session.input.{kind} requires an event_id")
    return event_id


def _decode_references(live: LiveInput, data: list[bytes]) -> tuple[bytes, ...]:
    return prepare_references(live, [_decode_image_bytes(item, source="reference image") for item in data])


def prepare_references(live: LiveInput, images: list[Image.Image]) -> tuple[bytes, ...]:
    """Fit decoded reference images to the output and encode them for the engine."""
    fitted = live.fit_references([ImageOps.exif_transpose(image) for image in images])
    return tuple(bytes(encode_png_uncompressed(image)) for image in fitted)


def apply_live_interaction(live: LiveInput, interaction: OmniInteractionPrompt) -> None:
    """Apply a ``session.interaction``: a live session takes prompt updates this way, and media in binary frames."""
    event = interaction["event"]
    prompt = event.get("prompt")
    if not isinstance(prompt, str) or event.get("multi_modal_data"):
        raise ValueError("a live_input session takes prompt updates only in session.interaction")
    live.set_prompt(interaction["event_id"], prompt)
