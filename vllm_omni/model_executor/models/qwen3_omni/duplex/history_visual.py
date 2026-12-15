# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen image normalization and visual-memory prompt labels."""

from collections.abc import Mapping, Sequence
from io import BytesIO

import pybase64
import regex as re
from PIL import Image
from vllm.multimodal.image import open_image

from vllm_omni.engine.duplex.session.visual_history import SessionVisualHistory


def decode_image(url: str) -> Image.Image:
    """Match the existing Qwen input_image normalization, without network I/O."""
    header, separator, encoded = url.partition(",")
    if not separator or not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError("Qwen visual history requires base64 image data URLs")
    with open_image(BytesIO(pybase64.b64decode(encoded, validate=True))) as image:
        image.thumbnail((448, 448))
        return image.convert("RGB").copy()


def visual_summary_text(history: SessionVisualHistory, messages: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    """Label resolved evidence with its current Session message positions."""
    result = []
    for item in history.summaries():
        first = history.inputs[int(item.first_source_id)].message_index
        last = history.inputs[int(item.last_source_id)].message_index
        source_text = []
        if messages:
            for index in (first, last):
                content = messages[index].get("content")
                source_text.append(
                    "\n".join(
                        str(part.get("text", ""))
                        for part in content or ()
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                )
        time_range = source_video_time_range(*source_text) if source_text else ""
        result.append(f"Visual observations from source messages {first + 1}–{last + 1}:\n{time_range}{item.text}")
    return tuple(result)


def source_video_time_range(first: str, last: str) -> str:
    """Keep frame-clock metadata separate from movable Session positions."""
    pattern = r"<([0-9]+(?:\.[0-9]+)?) seconds>"
    start, end = re.fullmatch(pattern, first.strip()), re.fullmatch(pattern, last.strip())
    if start is None or end is None:
        return ""
    return f"Source video time range: {start[1]}–{end[1]} seconds.\n"
