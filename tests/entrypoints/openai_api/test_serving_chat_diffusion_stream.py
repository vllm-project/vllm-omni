# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure-diffusion chat completions must honor ``stream=true`` (issue #4049)."""

import asyncio
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from vllm_omni.entrypoints.openai.protocol.chat_completion import OmniChatCompletionRequest
from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeDiffusionEngine:
    stage_configs: list = []

    def __init__(self, result):
        self.result = result
        self.prompts = []

    async def generate(self, prompt, sampling_params_list, request_id, **kwargs):
        self.prompts.append(prompt)
        yield self.result


def _text_result(text: str):
    return SimpleNamespace(
        final_output_type="text",
        multimodal_output={"text": text, "metadata": {"text": {"think_text": "hmm"}}},
    )


def _image_result():
    return SimpleNamespace(
        final_output_type="image",
        images=[Image.new("RGB", (4, 4))],
        multimodal_output={},
        stage_durations={},
        peak_memory_mb=0.0,
    )


def _serving_chat(result, **kwargs) -> tuple[OmniOpenAIServingChat, _FakeDiffusionEngine]:
    engine = _FakeDiffusionEngine(result)
    serving_chat = OmniOpenAIServingChat.for_diffusion(diffusion_engine=engine, model_name="sensenova", **kwargs)
    serving_chat._diffusion_extra_body_params = frozenset()
    serving_chat._diffusion_extra_output_params = frozenset({"think_text"})
    return serving_chat, engine


def _request(modalities: list[str], **kwargs) -> OmniChatCompletionRequest:
    return OmniChatCompletionRequest(
        model="sensenova",
        messages=[{"role": "user", "content": "Describe this image"}],
        modalities=modalities,
        **kwargs,
    )


def test_diffusion_chat_rejects_unknown_model_before_generation():
    serving_chat, engine = _serving_chat(_image_result())
    request = _request(["image"]).model_copy(update={"model": "missing-model"})
    response = asyncio.run(serving_chat._create_chat_completion(request))
    assert response.error.code == 404
    assert engine.prompts == []


@pytest.mark.parametrize("model", ["sensenova", "image-alias"])
def test_diffusion_chat_accepts_all_served_model_names(model):
    serving_chat, engine = _serving_chat(_image_result(), served_model_names=["sensenova", "image-alias"])
    request = _request(["image"]).model_copy(update={"model": model})
    response = asyncio.run(serving_chat._create_chat_completion(request))
    assert response.choices[0].message.content
    assert len(engine.prompts) == 1


async def _collect(generator) -> list:
    events = [event async for event in generator]
    assert events[-1] == "data: [DONE]\n\n"
    assert events.count("data: [DONE]\n\n") == 1
    return [json.loads(event.removeprefix("data: ")) for event in events[:-1]]


def test_text_output_streams_sse_chunks():
    serving_chat, engine = _serving_chat(_text_result("A cat on a mat."))
    request = _request(["text"], stream=True, stream_options={"include_usage": True})

    generator = asyncio.run(serving_chat._create_chat_completion(request))
    chunks = asyncio.run(_collect(generator))

    assert engine.prompts[0]["modalities"] == ["text"]
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    assert len({chunk["id"] for chunk in chunks}) == 1
    content_chunk, finish_chunk, usage_chunk = chunks
    assert content_chunk["choices"][0]["delta"] == {"role": "assistant", "content": "A cat on a mat."}
    assert content_chunk["choices"][0]["finish_reason"] is None
    assert finish_chunk["choices"][0]["finish_reason"] == "stop"
    assert finish_chunk["metrics"] == {"think_text": "hmm"}
    assert "usage" not in content_chunk and "usage" not in finish_chunk
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["completion_tokens"] == 5


def test_continuous_usage_is_attached_to_every_chunk():
    serving_chat, _ = _serving_chat(_text_result("A cat on a mat."))
    request = _request(["text"], stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True})

    generator = asyncio.run(serving_chat._create_chat_completion(request))
    chunks = asyncio.run(_collect(generator))

    content_chunk, finish_chunk, usage_chunk = chunks
    expected_usage = {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}
    for chunk in (content_chunk, finish_chunk):
        assert {k: chunk["usage"][k] for k in expected_usage} == expected_usage
    assert [chunk for chunk in chunks if chunk["choices"] == []] == [usage_chunk]
    assert {k: usage_chunk["usage"][k] for k in expected_usage} == expected_usage


def test_server_forced_usage_without_stream_options():
    serving_chat, _ = _serving_chat(_text_result("A cat on a mat."), enable_force_include_usage=True)

    generator = asyncio.run(serving_chat._create_chat_completion(_request(["text"], stream=True)))
    chunks = asyncio.run(_collect(generator))

    assert len(chunks) == 3
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["completion_tokens"] == 5


def test_usage_chunk_omitted_without_include_usage():
    serving_chat, _ = _serving_chat(_text_result("ok"))

    generator = asyncio.run(serving_chat._create_chat_completion(_request(["text"], stream=True)))
    chunks = asyncio.run(_collect(generator))

    assert len(chunks) == 2
    assert all("usage" not in chunk for chunk in chunks)


def test_image_output_streams_image_content():
    serving_chat, _ = _serving_chat(_image_result())

    generator = asyncio.run(serving_chat._create_chat_completion(_request(["image"], stream=True)))
    content_chunk, finish_chunk = asyncio.run(_collect(generator))

    assert content_chunk["modality"] == "image"
    image_content = content_chunk["choices"][0]["delta"]["content"]
    assert image_content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert finish_chunk["choices"][0]["finish_reason"] == "stop"


def test_non_stream_request_still_returns_full_response():
    serving_chat, _ = _serving_chat(_text_result("A cat on a mat."))

    response = asyncio.run(serving_chat._create_chat_completion(_request(["text"])))

    assert response.choices[0].message.content == "A cat on a mat."


@pytest.mark.parametrize("multistage", [False, True])
@pytest.mark.parametrize(
    ("request_options", "pillow_compress_level"),
    [
        pytest.param({}, None, id="default"),
        pytest.param({"output_compression": 33}, 6, id="compressed"),
        pytest.param({"output_compression": 100}, None, id="uncompressed"),
    ],
)
def test_generated_images_respect_output_compression(multistage, request_options, pillow_compress_level, monkeypatch):
    result = _image_result()
    result.images.extend([Image.new("L", (4, 3), 128), Image.new("RGBA", (2, 3), (12, 34, 56, 78))])
    serving_chat, _ = _serving_chat(result)
    request = _request(["image"], **request_options)
    pillow_compress_levels = []
    original_save = Image.Image.save

    def track_save(image, fp, format=None, **kwargs):
        assert format == "PNG"
        pillow_compress_levels.append(kwargs.get("compress_level"))
        return original_save(image, fp, format=format, **kwargs)

    monkeypatch.setattr(Image.Image, "save", track_save)
    if multistage:
        choices = serving_chat._create_image_choice(result, "assistant", request)
    else:
        choices = asyncio.run(serving_chat._create_chat_completion(request)).choices

    expected_saves = [] if request.output_compression == 100 else [pillow_compress_level] * len(result.images)
    assert pillow_compress_levels == expected_saves
    parts = choices[0].message.content
    for part, source in zip(parts, result.images, strict=True):
        assert part["type"] == "image_url"
        prefix, payload = part["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as decoded:
            assert decoded.format == "PNG"
            assert (decoded.mode, decoded.size) == (source.mode, source.size)
            assert decoded.tobytes() == source.tobytes()


@pytest.mark.parametrize("value", [-1, 101, 33.5, "100", True])
def test_chat_output_compression_rejects_invalid_values(value):
    with pytest.raises(ValidationError, match="output_compression"):
        _request(["image"], output_compression=value)
