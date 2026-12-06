# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``/v1/images/edits`` hands --max-generated-image-size to pipelines that pick their own output size.

With ``size=auto`` the endpoint can only check the limit against the input; Kandinsky ImageSR then upscales x4, so
the endpoint passes the limit in ``extra_args`` to the models that declare it, and to no other model.
"""

import io
from argparse import Namespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from vllm.entrypoints.openai.models.protocol import BaseModelPath

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.entrypoints.openai.api_server import router
from vllm_omni.entrypoints.openai.models.serving import _DiffusionServingModels
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras import MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG as KEY

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

SERVER_LIMIT = 1024 * 1024


class _Result:
    def __init__(self, image: Image.Image) -> None:
        self.images = [image]
        self.stage_durations: dict[str, float] = {}
        self.peak_memory_mb = 0.0


class _Engine:
    """A single-stage diffusion engine that records the sampling params of its last request."""

    def __init__(self, model_class_name: str) -> None:
        self.is_running = True
        self.od_config = OmniDiffusionConfig(
            model_class_name=model_class_name, supports_multimodal_inputs=True, max_multimodal_image_inputs=1
        )
        self.default_sampling_params_list = [OmniDiffusionSamplingParams()]
        self.sampling_params: OmniDiffusionSamplingParams | None = None

    def get_diffusion_od_config(self):
        return self.od_config

    async def generate(self, **kwargs):
        self.sampling_params = kwargs["sampling_params_list"][0]
        yield _Result(Image.new("RGB", (8, 8)))


def _png(size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return buffer.getvalue()


def _edit(model_class_name: str, server_limit: int | None) -> dict:
    engine = _Engine(model_class_name)
    app = FastAPI()
    app.include_router(router)
    app.state.supported_tasks = ("x2i",)
    app.state.engine_client = engine
    app.state.diffusion_engine = engine
    app.state.stage_configs = [{"stage_type": "diffusion"}]
    app.state.openai_serving_models = _DiffusionServingModels([BaseModelPath(name="sr", model_path="sr")])
    app.state.args = Namespace(max_generated_image_size=server_limit)
    response = TestClient(app).post(
        "/v1/images/edits", files=[("image", _png((512, 512)))], data={"prompt": "upscale", "size": "auto"}
    )
    assert response.status_code == 200, response.text
    assert engine.sampling_params is not None
    return engine.sampling_params.extra_args or {}


def test_edits_hands_the_server_limit_to_imagesr():
    assert _edit("KandinskyImageSRPipeline", SERVER_LIMIT)[KEY] == SERVER_LIMIT


@pytest.mark.parametrize(
    "model_class_name,server_limit", [("QwenImageEditPipeline", SERVER_LIMIT), ("KandinskyImageSRPipeline", None)]
)
def test_edits_leaves_other_models_and_unlimited_servers_alone(model_class_name, server_limit):
    assert KEY not in _edit(model_class_name, server_limit)
