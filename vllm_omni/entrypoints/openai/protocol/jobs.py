# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from typing import Literal

from pydantic import BaseModel, Field

from vllm_omni.entrypoints.openai.protocol.images import ImageGenerationRequest
from vllm_omni.entrypoints.openai.protocol.videos import VideoError, VideoGenerationStatus


class ImageJobRequest(ImageGenerationRequest):
    """Use the same generation parameters and defaults as synchronous images."""


class ImageJobResponse(BaseModel):
    """Image jobs follow the existing video job lifecycle."""

    id: str
    object: Literal["image"] = Field(default="image", description="Object type identifier.")
    model: str
    status: VideoGenerationStatus = VideoGenerationStatus.QUEUED
    progress: int = Field(default=0, ge=0, le=100)
    created_at: int = Field(default_factory=lambda: int(time.time()))
    completed_at: int | None = None
    expires_at: int | None = None
    error: VideoError | None = None
    media_type: str | None = None
    file_name: str | None = None
    inference_time_s: float | None = None
    output_headers: dict[str, str] = Field(default_factory=dict)


class ImageJobListResponse(BaseModel):
    object: Literal["list"] = Field(default="list", description="Object type identifier for list responses.")
    data: list[ImageJobResponse]
    has_more: bool
    first_id: str | None = None
    last_id: str | None = None


class ImageJobDeleteResponse(BaseModel):
    id: str
    object: Literal["image.deleted"] = Field(
        default="image.deleted", description="The object type that signals the deletion response."
    )
    deleted: bool = True
