#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gradio demo for `/v1/realtime/video`.

Usage:
    python gradio_demo.py --host 127.0.0.1 --port 7860

Start a vLLM-Omni server with streaming output enabled first, for example:
    vllm serve BestWishYsh/Helios-Distilled --omni --diffusion-streaming-output --port 8000
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pybase64
import soundfile
from PIL import Image

try:
    import gradio as gr
except ImportError:
    raise ImportError("gradio is required to run this demo. Install it with: pip install 'vllm-omni[demo]'") from None

DEFAULT_PROMPT = "A vibrant tropical fish swimming gracefully among colorful coral reefs in a clear, turquoise ocean. The fish has bright blue and yellow scales with a small, distinctive orange spot on its side, its fins moving fluidly. The coral reefs are alive with a variety of marine life, including small schools of colorful fish and sea turtles gliding by. The water is crystal clear, allowing for a view of the sandy ocean floor below. The reef itself is adorned with a mix of hard and soft corals in shades of red, orange, and green. The photo captures the fish from a slightly elevated angle, emphasizing its lively movements and the vivid colors of its surroundings. A close-up shot with dynamic movement."
DEFAULT_TRANSITION_CHUNKS = 3
HELIOS_MODEL = "BestWishYsh/Helios-Distilled"
HY_NOMAS_MODEL = "tencent/Hy-Nomas-Diffusers"
PROMPT_UPDATE_HEADERS = ["At (s)", "Prompt", "Transition Chunks"]
PROMPT_UPDATE_VALUES = [
    [
        4,
        (
            "An underwater tornado appears and affects the ocean floor in a dramatic and chaotic scene. "
            "The water is murky, swirling violently, carrying debris and marine life into the vortex. "
            "The tropical fish on the scene all swim in panic, trying to avoid the powerful currents. "
            "The camera remains stationary, capturing the intensity of the underwater tornado as it disrupts the serene ocean floor. "
            "Close-up shot emphasizing the turbulent motion and destruction."
        ),
        3,
    ],
    [
        11,
        (
            "The swirling underwater vortex now seizes a heavy, encrusted treasure chest, its lid flapping open as it is smashed onto the ocean floor. "
            "Gold coins and silver trinkets spill out, glittering briefly in the murky water before being swept instantly into the violent funnel. "
            "The heavy wooden box tumbles end over end, colliding with floating rocks and adding to the debris field. "
            "Swirling sediment and bubbles surround the spilling fortune, highlighting the chaotic power of the storm as it ravages the seabed. "
            "Close-up shot emphasizing the turbulent motion and destruction."
        ),
        3,
    ],
]
VIDEO_STREAM_VIEW_HTML = Path(__file__).with_name("video-stream-view.html")
VIDEO_STREAM_VIEW_JS = Path(__file__).with_name("video-stream-view.js")


class ScheduledPromptUpdate(TypedDict):
    at: float
    prompt: str
    transition_chunks: int


def _maybe_set(payload: dict[str, Any], key: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str):
        payload[key] = value.strip()
    else:
        payload[key] = value


def _optional_int(value: int | float | None) -> int | None:
    return None if value is None else int(value)


def _optional_float(value: int | float | None) -> float | None:
    return None if value is None else float(value)


def _normalize_prompt_update_row(row: list[Any] | tuple[Any, ...]) -> tuple[Any, Any, Any]:
    values = []
    for v in row[: len(PROMPT_UPDATE_HEADERS)]:
        if isinstance(v, str):
            values.append(v.strip() or None)
        elif isinstance(v, float) and math.isnan(v):
            values.append(None)
        else:
            values.append(v)
    while len(values) < len(PROMPT_UPDATE_HEADERS):
        values.append(None)
    return values[0], values[1], values[2]  # pyright: ignore[reportIndexIssue]


def _prompt_update_row_is_empty(row: list[Any] | tuple[Any, ...]) -> bool:
    at, prompt, transition = _normalize_prompt_update_row(row)
    return at is None and prompt is None and transition is None


def _parse_prompt_update_row(
    row: list[Any] | tuple[Any, ...], *, index: int, hy_nomas: bool = False
) -> ScheduledPromptUpdate:
    at_val, prompt_val, transition_val = _normalize_prompt_update_row(row)
    row_label = f"Prompt update row {index + 1}"

    if at_val is None or prompt_val is None:
        raise gr.Error(f"{row_label} requires both At (s) and Prompt.")

    try:
        at = float(at_val)
    except (TypeError, ValueError) as exc:
        raise gr.Error(f"{row_label}: At (s) must be a number.") from exc
    if at < 0:
        raise gr.Error(f"{row_label}: At (s) must be >= 0.")

    prompt = str(prompt_val).strip()
    if not prompt:
        raise gr.Error(f"{row_label}: Prompt must be a non-empty string.")

    transition_chunks = 0 if hy_nomas else DEFAULT_TRANSITION_CHUNKS
    if transition_val is not None:
        try:
            transition_chunks = int(transition_val)
        except (TypeError, ValueError) as exc:
            raise gr.Error(f"{row_label}: Transition Chunks must be an integer.") from exc
        if transition_chunks < 0:
            raise gr.Error(f"{row_label}: Transition Chunks must be >= 0.")
        if hy_nomas and float(transition_val) != 0:
            raise gr.Error(f"{row_label}: Hy-Nomas requires Transition Chunks to be 0.")

    return {
        "at": at,
        "prompt": prompt,
        "transition_chunks": transition_chunks,
    }


def _parse_prompt_updates_dataframe(
    rows: list[list[Any]] | None, *, hy_nomas: bool = False
) -> list[ScheduledPromptUpdate]:
    if not rows or (len(rows) == 1 and _prompt_update_row_is_empty(rows[0])):
        return []

    updates: list[ScheduledPromptUpdate] = []
    for index, row in enumerate(rows):
        if _prompt_update_row_is_empty(row):
            raise gr.Error(f"Prompt update row {index + 1} cannot be empty when multiple rows are present.")
        updates.append(_parse_prompt_update_row(row, index=index, hy_nomas=hy_nomas))
    return sorted(updates, key=lambda update: update["at"])


def _build_session_start(
    *,
    model: str,
    prompt: str,
    negative_prompt: str | None,
    width: int | float | None,
    height: int | float | None,
    fps: int | float | None,
    num_frames: int | float | None,
    num_inference_steps: int | float | None,
    guidance_scale: int | float | None,
    guidance_scale_2: int | float | None,
    boundary_ratio: int | float | None,
    flow_shift: int | float | None,
    true_cfg_scale: int | float | None,
    seed: int | float | None,
    hy_nomas: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "session.start",
        "model": model,
        "prompt": prompt,
        "format": "m4s",
    }

    _maybe_set(payload, "negative_prompt", negative_prompt)
    _maybe_set(payload, "width", _optional_int(width))
    _maybe_set(payload, "height", _optional_int(height))
    _maybe_set(payload, "fps", _optional_int(fps))
    _maybe_set(payload, "num_frames", _optional_int(num_frames))
    _maybe_set(payload, "num_inference_steps", _optional_int(num_inference_steps))
    _maybe_set(payload, "guidance_scale", _optional_float(guidance_scale))
    _maybe_set(payload, "guidance_scale_2", _optional_float(guidance_scale_2))
    _maybe_set(payload, "boundary_ratio", _optional_float(boundary_ratio))
    _maybe_set(payload, "flow_shift", _optional_float(flow_shift))
    _maybe_set(payload, "true_cfg_scale", _optional_float(true_cfg_scale))
    _maybe_set(payload, "seed", _optional_int(seed))

    if not hy_nomas and "Helios" in model:
        payload["extra_params"] = {
            "is_enable_stage2": True,
            "pyramid_num_stages": 3,
            "pyramid_num_inference_steps_list": [1, 1, 1],
            "is_amplify_first_chunk": True,
        }

    return payload


def _set_optional_field_enabled(enabled: bool) -> Any:
    return gr.update(interactive=enabled)


def _model_preset(preset: str) -> tuple[str, int, int, int, list[list[Any]]]:
    if preset == "Hy-Nomas":
        return HY_NOMAS_MODEL, 24, 241, 8, [[None, None, None]]
    return HELIOS_MODEL, 16, 429, 50, PROMPT_UPDATE_VALUES


def _media_data_url(data: bytes, media_type: str) -> str:
    return f"data:{media_type};base64,{pybase64.b64encode(data).decode('ascii')}"
