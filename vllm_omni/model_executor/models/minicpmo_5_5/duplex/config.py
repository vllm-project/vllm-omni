# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-session MiniCPM-o 5.5 duplex options."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DuplexOptions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    sampling_dtype: Literal["model", "float32"] = "model"
    temperature: float = Field(0.7, ge=0)
    top_k: int = Field(100, ge=-1)
    top_p: float = Field(0.8, gt=0, le=1)
    repetition_penalty: float = Field(1.05, gt=0)
    repetition_window_size: int = Field(512, ge=0)
    length_penalty: float = Field(1.0, gt=0)
    max_new_speak_tokens_per_chunk: int = Field(20, ge=3)
    force_listen_count: int = Field(0, ge=0)
    allow_proactive_speech: bool = False
    ls_decision_mode: Literal["binary", "binary_sample"] = "binary"
    ls_speak_threshold: float = Field(0.3, ge=0, le=1)
    slot_protocol: bool = True
    listening_budget: int = Field(45, ge=1, le=512)
    speaking_budget: int = Field(25, ge=1, le=512)


OPTIONS_KEY = "minicpmo55_duplex_options"
