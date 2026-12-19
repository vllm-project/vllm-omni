# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming attention policy of SenseNova-Realita V1.0 (the values of the released `configs/inference.yaml`)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionConfig:
    chunk_size: int = 5
    sink_chunk_num: int = 1
    latest_chunk_num: int = 2
    audio_latest_chunk_num: int = 7
    media_rope_max_chunk_offset: int = 7
    sink_text_condition: bool = True
    sink_ref_condition: bool = True
    motion_prompt_origin: int = 20480
    media_origin: int = 30000
