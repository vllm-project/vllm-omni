# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

MODEL_ID = "tencent/Hy-Nomas-Diffusers"
REQUIRED_FILES = (
    "modular_model_index.json",
    "transformer/config.json",
    "decoder/config.json",
    "scheduler/scheduler_config.json",
)


@dataclass(frozen=True)
class HyNomasARConfig:
    height: int = 704
    width: int = 1280
    chunk_latent_frames: int = 16
    max_latent_frames: int = 120
    max_segments: int = 16
    session_capacity: int = 1
    history_mode: str = "full"
    history_latent_frames: int = 72
    max_total_latent_frames: int = 4096
    max_total_segments: int = 1024
    history_archive_max_bytes: int = 0
    history_archive_max_frames: int = 4096
    pause_max_sessions: int = 0
    pause_max_bytes: int = 0
    pause_ttl_seconds: int = 300

    @property
    def max_chunk_latent_frames(self) -> int:
        # Reference chunk-AR merges tails shorter than half a nominal chunk.
        return self.chunk_latent_frames + max(0, self.chunk_latent_frames // 2 - 1)

    @classmethod
    def from_args(cls, args: Mapping[str, Any]) -> HyNomasARConfig:
        values = {name: args.get(f"ar_{name}", info.default) for name, info in cls.__dataclass_fields__.items()}
        mode = values.pop("history_mode")
        archive_bytes = values.pop("history_archive_max_bytes")
        pause_sessions = values.pop("pause_max_sessions")
        pause_bytes = values.pop("pause_max_bytes")
        if type(archive_bytes) is not int or archive_bytes < 0:
            raise ValueError("Hy-Nomas ar_history_archive_max_bytes must be a nonnegative integer.")
        if archive_bytes and mode != "recent":
            raise ValueError("Hy-Nomas CPU history archival requires ar_history_mode=recent.")
        if mode not in ("full", "recent"):
            raise ValueError("Hy-Nomas ar_history_mode must be full or recent.")
        if any(type(limit) is not int or limit < 0 for limit in (pause_sessions, pause_bytes)):
            raise ValueError("Hy-Nomas pause count and byte limits must be nonnegative integers.")
        if bool(pause_sessions) != bool(pause_bytes) or (pause_sessions and mode != "recent"):
            raise ValueError("Hy-Nomas pause requires recent history and positive count and byte limits.")
        for name, value in values.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"Hy-Nomas ar_{name} must be a positive integer.")
        if values["height"] % 32 or values["width"] % 32:
            raise ValueError("Hy-Nomas ar_height and ar_width must be multiples of 32.")
        if values["chunk_latent_frames"] > values["max_latent_frames"]:
            raise ValueError("Hy-Nomas ar_chunk_latent_frames must not exceed ar_max_latent_frames.")
        if mode == "recent" and values["chunk_latent_frames"] > values["history_latent_frames"]:
            raise ValueError("Hy-Nomas nominal chunk size must not exceed its recent history budget.")
        return cls(
            history_mode=mode,
            history_archive_max_bytes=archive_bytes,
            pause_max_sessions=pause_sessions,
            pause_max_bytes=pause_bytes,
            **values,
        )
