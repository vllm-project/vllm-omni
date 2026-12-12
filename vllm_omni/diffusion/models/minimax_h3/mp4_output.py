# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 configuration for the shared chunked MP4 consumer."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class H3MP4OutputOptions:
    max_pending: int = 2
    transfer_slots: int = 2
    max_pending_bytes: int = 256 * 1024**2
    single_chunk: bool = False
    finish_overlap: bool = False


def resolve_h3_mp4_output(
    additional_config: Mapping[str, object] | None, *, max_pending: int = 2
) -> H3MP4OutputOptions:
    """Resolve explicit output options without changing legacy call defaults."""
    config = (additional_config or {}).get("video_mp4_output", {})
    if not isinstance(config, Mapping):
        raise ValueError("video_mp4_output must be an object")
    integers = {"max_pending": max_pending, "transfer_slots": 2, "max_pending_bytes": 256 * 1024**2}
    flags = {"single_chunk": False, "finish_overlap": False}
    unknown = config.keys() - integers.keys() - flags.keys()
    if unknown:
        raise ValueError(f"Unknown video_mp4_output options: {sorted(unknown)}")
    for key, default in integers.items():
        value = config.get(key, default)
        minimum = 0 if key == "transfer_slots" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"video_mp4_output.{key} must be an integer >= {minimum}")
        integers[key] = value
    for key, default in flags.items():
        value = config.get(key, default)
        if not isinstance(value, bool):
            raise ValueError(f"video_mp4_output.{key} must be a boolean")
        flags[key] = value
    return H3MP4OutputOptions(
        max_pending=integers["max_pending"],
        transfer_slots=integers["transfer_slots"],
        max_pending_bytes=integers["max_pending_bytes"],
        single_chunk=flags["single_chunk"],
        finish_overlap=flags["finish_overlap"],
    )
