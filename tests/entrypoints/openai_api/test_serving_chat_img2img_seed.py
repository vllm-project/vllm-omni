# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Chat img2img must pass the request seed to the source image's VAE sample.

``/v1/images/edits`` already sets ``vae_generator_seed``; without it on
``/v1/chat/completions`` the AR stage samples the source-image posterior from
its global RNG and the same request returns a different image each time
(https://github.com/vllm-project/vllm-omni/issues/12068).
"""

import asyncio
import base64
from io import BytesIO
from typing import Any

import pytest
from PIL import Image
from vllm import SamplingParams

from tests.entrypoints.openai_api import test_serving_chat_ar_cap as harness
from vllm_omni.entrypoints.openai.protocol.chat_completion import OmniChatCompletionRequest
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _png_b64() -> str:
    buffer = BytesIO()
    Image.new("RGB", (16, 16), "red").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


class _CapturingEngine(harness._EngineStub):
    def generate(self, **kwargs):
        self._captured["prompt"] = kwargs["prompt"]
        return super().generate(**kwargs)


def _run(monkeypatch, *, reference_images, extra_body=None, request_seed=None, request=None) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    engine = _CapturingEngine(captured)
    chat = harness._build_chat(monkeypatch, engine)
    if request is None:
        monkeypatch.setattr(chat, "_normalize_diffusion_request_args", lambda request: ({}, dict(extra_body)))
    else:
        monkeypatch.setattr(
            chat,
            "_normalize_diffusion_request_args",
            OmniOpenAIServingChat._normalize_diffusion_request_args.__get__(chat),
        )
    monkeypatch.setattr(
        chat, "_extract_diffusion_prompt_and_images_from_messages", lambda messages: ("add a hat", reference_images)
    )
    monkeypatch.setattr(
        chat,
        "_build_sampling_params_list_from_request",
        lambda request: [SamplingParams(max_tokens=4353), SamplingParams()],
    )
    if request is None:
        request = harness._chat_request(["image"])
        request.seed = request_seed
    asyncio.run(chat._create_chat_completion(request, None))
    return captured["prompt"]


@pytest.mark.parametrize(
    ("extra_body", "request_seed"),
    [({"seed": 42}, None), ({}, 42), ({"seed": 42}, 7)],
    ids=["extra_body", "request_field", "extra_body_wins"],
)
def test_chat_img2img_passes_the_seed_to_the_vae_sample(monkeypatch, extra_body, request_seed):
    prompt = _run(monkeypatch, reference_images=[_png_b64()], extra_body=extra_body, request_seed=request_seed)

    assert prompt["modalities"] == ["img2img"]
    assert prompt["mm_processor_kwargs"]["vae_generator_seed"] == 42


def test_chat_img2img_without_seed_sets_none(monkeypatch):
    prompt = _run(monkeypatch, reference_images=[_png_b64()], extra_body={})

    assert prompt["mm_processor_kwargs"] == {"modalities": ["img2img"]}


def test_chat_text2img_does_not_set_a_vae_seed(monkeypatch):
    prompt = _run(monkeypatch, reference_images=[], extra_body={"seed": 42})

    assert prompt["mm_processor_kwargs"] == {"modalities": ["image"]}


def test_root_seed_of_a_real_request_reaches_the_vae_sample(monkeypatch):
    request = OmniChatCompletionRequest(
        model="bagel",
        messages=[{"role": "user", "content": "add a hat"}],
        modalities=["image"],
        seed=42,
    )

    prompt = _run(monkeypatch, reference_images=[_png_b64()], request=request)

    assert prompt["mm_processor_kwargs"]["vae_generator_seed"] == 42
