# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from typing import Literal

from pydantic import BaseModel, Field

from vllm_omni.entrypoints.openai.protocol.images import ImageGenerationRequest
from vllm_omni.entrypoints.openai.protocol.videos import VideoError, VideoGenerationStatus


class ImageJobRequest(ImageGenerationRequest):
    """Use the same generation parameters and defaults as synchronous images."""


class MediaJobResponse(BaseModel):
    """Image, speech, and audio jobs follow the existing video job lifecycle."""

    id: str
    object: Literal["image", "speech", "audio"]
    model: str
    status: VideoGenerationStatus = VideoGenerationStatus.QUEUED
    progress: int = Field(default=0, ge=0, le=100)
    created_at: int = Field(default_factory=lambda: int(time.time()))
    completed_at: int | None = None
    expires_at: int | None = None
    error: VideoError | None = None
    media_type: str | None = None
    output_format: str | None = None
    file_name: str | None = None
    inference_time_s: float | None = None
    output_headers: dict[str, str] = Field(default_factory=dict)
    engine_request_id: str | None = Field(default=None, exclude=True)


class MediaJobListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[MediaJobResponse]
    has_more: bool
    first_id: str | None = None
    last_id: str | None = None


class MediaJobDeleteResponse(BaseModel):
    id: str
    object: Literal["image.deleted", "speech.deleted", "audio.deleted"]
    deleted: bool = True
