# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Image job lifecycle events and output persistence."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.datastructures import State
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.logger import init_logger

from vllm_omni.diffusion.data import is_diffusion_request_started_output
from vllm_omni.entrypoints.openai import stores
from vllm_omni.entrypoints.openai.generation_jobs import register_job, run_generation_job, save_job_output
from vllm_omni.entrypoints.openai.protocol.images import ImageGenerationResponse
from vllm_omni.entrypoints.openai.protocol.jobs import ImageJobResponse
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationStatus, file_extension
from vllm_omni.entrypoints.openai.storage import STORAGE_MANAGER
from vllm_omni.metrics.utils import iter_request_output_items

logger = init_logger(__name__)


@dataclass
class ImageJobContext:
    job_id: str
    _started: bool = False

    async def mark_started(self) -> None:
        if self._started:
            return
        await stores.JOB_STORE.update_fields(self.job_id, {"status": VideoGenerationStatus.IN_PROGRESS})
        self._started = True

    async def consume_lifecycle(self, output: object) -> bool:
        if is_diffusion_request_started_output(output):
            await self.mark_started()
            return True
        if getattr(output, "finished", False) and any(
            getattr(item, "finish_reason", None) == "abort" for item in iter_request_output_items(output)
        ):
            raise HTTPException(500, "Image generation was aborted.")
        return False


async def submit_image_job(
    job: ImageJobResponse,
    generate: Callable[[], Awaitable[ImageGenerationResponse | Response | ErrorResponse]],
    app_state: State,
) -> ImageJobResponse:
    async def generate_and_save() -> dict[str, Any]:
        result = await generate()
        if isinstance(result, ErrorResponse):
            raise HTTPException(status_code=result.error.code, detail=result.error.message)
        # The synchronous route can leave JSON serialization to FastAPI.
        if isinstance(result, ImageGenerationResponse):
            result = JSONResponse(content=result.model_dump(mode="json"))
        if result.status_code >= 400:
            payload = json.loads(result.body)
            error = payload.get("error", payload)
            raise HTTPException(result.status_code, error.get("message", error))
        if isinstance(result, StreamingResponse):
            chunks = [chunk async for chunk in result.body_iterator]
            data = b"".join(chunks)
        else:
            data = bytes(result.body)
        if not data:
            raise ValueError("Generation produced an empty file.")
        media_type = result.media_type or "application/octet-stream"
        extension = file_extension(media_type)
        saved = await save_job_output(STORAGE_MANAGER, data, job.id)
        return {
            "completed_at": saved.created_at,
            "expires_at": saved.expires_at,
            "file_name": f"{job.id}.{extension}",
            "media_type": media_type,
            "output_headers": {
                name: value
                for name, value in result.headers.items()
                if name.startswith("x-") or name == "access-control-expose-headers"
            },
        }

    return await register_job(job, lambda: run_generation_job(job, generate_and_save, _cleanup_image_job, app_state))


async def _cleanup_image_job(job_id: str) -> bool:
    try:
        await STORAGE_MANAGER.delete(job_id)
        return True
    except Exception:
        logger.exception("Could not clean up image job %s", job_id)
        return False
