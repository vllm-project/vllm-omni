# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Definitions running and validating individual tasks, e.g., text to image,
image to image, and so on. These are called by the core test runner.
"""

import base64
import io
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TypeAlias

import numpy as np
import pytest
from PIL import Image

from benchmarks.accuracy.common import pil_to_png_bytes
from tests.helpers.assertions import assert_images_generations_response
from tests.helpers.runtime import (
    DiffusionResponse,
    OmniServer,
    OnlineOmniClient,
    dummy_messages_from_mix_data,
)
from tests.model_tests.config_types import ModelTasks, ModelTypeMarker, PromptFormatter
from tests.model_tests.model_builders.model_params import (
    DIFFUSION_AUDIO_PARAMS,
    IMAGE_DIMS,
    IMAGE_EDIT_FORM_DATA,
    IMAGE_GEN_EXTRA_BODY,
    MULTI_IMAGE_GEN_EXTRA_BODY,
    MULTI_TEXT_PARAMS,
    QWEN3_OMNI_MOE_AUDIO_EXTRA_BODY,
    TEXT_PARAMS,
    TTS_AUDIO_PARAMS,
    VIDEO_GEN_FORM_DATA,
    get_multi_output_params,
)
from tests.model_tests.model_settings import MODEL_TEST_SETTINGS
from tests.model_tests.validators import (
    get_offline_images,
    get_offline_videos,
    get_online_images,
    get_online_omni_response,
    get_online_videos,
    validate_audio_determinism,
    validate_image_gen_determinism,
    validate_images,
    validate_offline_speech,
    validate_speech,
    validate_text_choices,
    validate_video_frames,
    validate_video_gen_determinism,
)
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniSamplingParams, OmniTextPrompt
from vllm_omni.outputs import OmniRequestOutput

PROMPT = "Dummy prompt"
INPUT_IMAGE = Image.new("RGB", IMAGE_DIMS)

OMNI_TEXT_PROMPT = "Hello, briefly describe yourself."
OMNI_SPEECH_PROMPT = "Say: hello world"


@dataclass
class OfflineTaskInputs:
    omni: Omni
    sampling_params: list[OmniSamplingParams]
    prompt_formatter: PromptFormatter | None = None
    check_i2v_t2v_divergence: bool = True


OnlineTaskRunner: TypeAlias = Callable[[OmniServer, OnlineOmniClient, str], None]
OfflineTaskRunner: TypeAlias = Callable[[OfflineTaskInputs], None]


@dataclass(frozen=True)
class TaskRunner:
    offline: OfflineTaskRunner
    online: OnlineTaskRunner


### Offline helpers
def _generate(inputs: OfflineTaskInputs, prompt: OmniTextPrompt) -> list[OmniRequestOutput]:
    request = inputs.prompt_formatter(prompt, inputs.omni.model) if inputs.prompt_formatter else prompt
    return inputs.omni.generate(request, inputs.sampling_params)


def _run_offline_t2i(inputs: OfflineTaskInputs):
    return _generate(inputs, {"prompt": PROMPT, "modalities": ["image"]})


def _run_offline_t2v(inputs: OfflineTaskInputs):
    return _generate(inputs, {"prompt": PROMPT})


def _run_offline_with_image(inputs: OfflineTaskInputs):
    return _generate(inputs, {"prompt": PROMPT, "multi_modal_data": {"image": INPUT_IMAGE}})


### Online helpers
def _build_online_image_data_url() -> str:
    """Get a valid base 64 encoded data URL corresponding to an image."""
    buf = io.BytesIO()
    INPUT_IMAGE.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def _run_online_t2i(
    server: OmniServer, client: OnlineOmniClient, extra_body: dict | None = None
) -> list[DiffusionResponse]:
    """Run a text to image request through the server."""
    messages = dummy_messages_from_mix_data(content_text=PROMPT)
    request_config = {
        "model": server.model,
        "messages": messages,
        "modalities": ["image"],
        "extra_body": extra_body or IMAGE_GEN_EXTRA_BODY,
    }
    return client.send_diffusion_request(request_config)


def _run_online_i2i(
    server: OmniServer, client: OnlineOmniClient, extra_body: dict | None = None
) -> list[DiffusionResponse]:
    """Run an image to image request through the server."""
    image_data_url = _build_online_image_data_url()
    messages = dummy_messages_from_mix_data(
        content_text=PROMPT,
        image_data_url=image_data_url,
    )
    request_config = {
        "model": server.model,
        "messages": messages,
        "modalities": ["image"],
        "extra_body": extra_body or IMAGE_GEN_EXTRA_BODY,
    }
    return client.send_diffusion_request(request_config)


def _build_online_image_edits_request(model: str, num_images: int) -> dict[str, Any]:
    """Build a multipart ``/v1/images/edits`` request with repeated image fields."""
    files = [
        ("image", (f"image_{index}.png", pil_to_png_bytes(INPUT_IMAGE), "image/png")) for index in range(num_images)
    ]
    return {
        "data": {"model": model, "prompt": PROMPT, **IMAGE_EDIT_FORM_DATA},
        "files": files,
    }


### Offline task runners
def _run_offline_text(inputs: OfflineTaskInputs, n: int = 1):
    outputs = _generate(inputs, {"prompt": OMNI_TEXT_PROMPT, "modalities": ["text"]})
    assert len(outputs) == 1
    choices = outputs[0].outputs
    validate_text_choices(choices, n)
    for choice in choices:
        assert choice.text is not None and len(choice.token_ids) > 0
    return [list(choice.token_ids) for choice in choices]


def run_text_to_text(inputs: OfflineTaskInputs):
    _run_offline_text(inputs)


def run_text_to_image(inputs: OfflineTaskInputs):
    """Run and validate a text to image request."""
    validate_images(get_offline_images(_run_offline_t2i(inputs)))


def run_image_to_image(inputs: OfflineTaskInputs):
    """Run and validate an image to image request."""
    validate_images(get_offline_images(_run_offline_with_image(inputs)))


def run_text_to_video(inputs: OfflineTaskInputs):
    """Run and validate a text to video request."""
    frames = get_offline_videos(_run_offline_t2v(inputs))
    validate_video_frames(frames, inputs.sampling_params)


def run_image_to_video(inputs: OfflineTaskInputs):
    """Run and validate an image to video request.

    LTX2Pipeline uses a unified text/image entry and can fall back to T2V if
    the image never reaches conditioning, so also run T2V with the same seed
    and prompt and assert the outputs differ; a regression that silently
    drops the input image would otherwise still pass a "did we get a valid
    video back" check alone. Pipelines that mandate an image and fail closed
    without one (SANA-Video I2V) set check_i2v_t2v_divergence=False: a dropped
    image raises instead of silently degrading, so the T2V comparison is moot.
    """
    i2v_video = get_offline_videos(_run_offline_with_image(inputs))
    validate_video_frames(i2v_video, inputs.sampling_params)[0]
    if not inputs.check_i2v_t2v_divergence:
        return
    t2v_video = get_offline_videos(_run_offline_t2v(inputs))
    validate_video_frames(t2v_video, inputs.sampling_params)[0]

    assert not np.array_equal(i2v_video, t2v_video), (
        "I2V output is identical to T2V output with the same seed and prompt; "
        "the input image may not be reaching conditioning."
    )


def _run_offline_audio(inputs: OfflineTaskInputs):
    if not isinstance(inputs.sampling_params[0], OmniDiffusionSamplingParams):
        outputs = _generate(inputs, {"prompt": OMNI_SPEECH_PROMPT, "modalities": ["audio"]})
        return validate_offline_speech(outputs)

    outputs = _generate(inputs, {"prompt": PROMPT})
    assert len(outputs) == 1
    audio = outputs[0].multimodal_output["audio"]
    assert getattr(audio, "numel", lambda: len(audio))() > 0
    sample_rate = outputs[0].multimodal_output.get("audio_sample_rate", outputs[0].multimodal_output.get("sr"))
    assert sample_rate is not None
    assert int(sample_rate) > 0
    return audio


def run_text_to_audio(inputs: OfflineTaskInputs):
    _run_offline_audio(inputs)


def run_determinism(inputs: OfflineTaskInputs, task_type: ModelTasks):
    """Checks for determinism, dispatching by task type."""
    if task_type == ModelTasks.TEXT_TO_TEXT:
        assert _run_offline_text(inputs) == _run_offline_text(inputs)
        return
    if task_type == ModelTasks.TEXT_TO_AUDIO:
        validate_audio_determinism(_run_offline_audio(inputs), _run_offline_audio(inputs))
        return
    if task_type in (ModelTasks.TEXT_TO_IMAGE, ModelTasks.IMAGE_TO_IMAGE):
        run = _run_offline_t2i if task_type == ModelTasks.TEXT_TO_IMAGE else _run_offline_with_image
        validate_image_gen_determinism(get_offline_images(run(inputs)), get_offline_images(run(inputs)))
    elif task_type in (ModelTasks.TEXT_TO_VIDEO, ModelTasks.IMAGE_TO_VIDEO):
        run = _run_offline_t2v if task_type == ModelTasks.TEXT_TO_VIDEO else _run_offline_with_image
        validate_video_gen_determinism(
            inputs.sampling_params, get_offline_videos(run(inputs)), get_offline_videos(run(inputs))
        )
    else:
        raise ValueError(f"Task type {task_type} is not yet supported for determinism checks")


def run_multi_output(inputs: OfflineTaskInputs, task_type: ModelTasks):
    """Checks for multi-output, dispatching by task type."""
    if task_type == ModelTasks.TEXT_TO_AUDIO:
        pytest.skip("Multi-output audio generation is not yet supported.")
    inputs = replace(inputs, sampling_params=get_multi_output_params(inputs.sampling_params, task_type))
    if task_type == ModelTasks.TEXT_TO_TEXT:
        _run_offline_text(inputs, n=2)
    elif task_type in (ModelTasks.TEXT_TO_IMAGE, ModelTasks.IMAGE_TO_IMAGE):
        run = _run_offline_t2i if task_type == ModelTasks.TEXT_TO_IMAGE else _run_offline_with_image
        validate_images(get_offline_images(run(inputs)), expected_n=2)
    elif task_type in (ModelTasks.TEXT_TO_VIDEO, ModelTasks.IMAGE_TO_VIDEO):
        run = _run_offline_t2v if task_type == ModelTasks.TEXT_TO_VIDEO else _run_offline_with_image
        validate_video_frames(get_offline_videos(run(inputs)), inputs.sampling_params, expected_n=2)
    else:
        raise ValueError(f"Task type {task_type} is not yet supported for multi-output checks")


def _run_online_t2v(
    server: OmniServer, client: OnlineOmniClient, form_data: dict | None = None
) -> list[DiffusionResponse]:
    """Run a text to video request through the server's /v1/videos API."""
    data = dict(form_data or VIDEO_GEN_FORM_DATA)
    data.setdefault("prompt", PROMPT)
    data.setdefault("model", server.model)
    return client.send_video_diffusion_request({"form_data": data})


def _run_online_i2v(server: OmniServer, client: OnlineOmniClient) -> list[DiffusionResponse]:
    """Run an image to video request through the server's /v1/videos API."""
    data = dict(VIDEO_GEN_FORM_DATA)
    data.setdefault("prompt", PROMPT)
    data.setdefault("model", server.model)
    image_data_url = _build_online_image_data_url()
    return client.send_video_diffusion_request({"form_data": data, "image_reference": image_data_url})


def _run_online_audio(server: OmniServer, client: OnlineOmniClient, model_type: ModelTypeMarker) -> bytes:
    if model_type == ModelTypeMarker.OMNI:
        responses = client.send_omni_request(
            {
                "model": server.model,
                "messages": dummy_messages_from_mix_data(content_text=OMNI_SPEECH_PROMPT),
                "modalities": ["audio"],
                "extra_body": QWEN3_OMNI_MOE_AUDIO_EXTRA_BODY,
            }
        )
        return validate_speech(get_online_omni_response(responses))

    if model_type == ModelTypeMarker.TTS:
        body = {"model": server.model, "input": OMNI_SPEECH_PROMPT, **TTS_AUDIO_PARAMS}
        results = client.send_audio_speech_http_request({"json": body})
    else:
        body = {"model": server.model, "input": PROMPT, **DIFFUSION_AUDIO_PARAMS}
        results = client.send_audio_generate_http_request({"json": body})
    assert len(results) == 1
    assert results[0].status_code == 200
    assert results[0].content
    return results[0].content


def run_online_text_to_audio(server: OmniServer, client: OnlineOmniClient, model_name: str):
    _run_online_audio(server, client, MODEL_TEST_SETTINGS[model_name].model_type_marker)


### Online task runners
def run_online_text_to_image(server: OmniServer, client: OnlineOmniClient, _model_name: str):
    """Run and validate a text to image request through the server."""
    validate_images(get_online_images(_run_online_t2i(server, client)))


def run_online_image_to_image(server: OmniServer, client: OnlineOmniClient, model_name: str):
    validate_images(get_online_images(_run_online_i2i(server, client)))

    # Every I2I pipeline gets a single-image edit. Only test rejection when
    # the server enforces a limit (see _get_max_edit_input_images).
    metadata = get_diffusion_model_metadata(model_name)
    limit = metadata.max_multimodal_image_inputs if metadata.supports_multimodal_inputs else 1
    counts = {1}
    if limit is not None and limit > 0:
        counts.update((limit, limit + 1))
    for count in sorted(counts):
        run_online_image_edits(server, client, count, limit)


def run_online_image_edits(
    server: OmniServer,
    client: OnlineOmniClient,
    num_images: int,
    max_multimodal_image_inputs: int | None,
):
    """Run and validate one request through ``/v1/images/edits``."""
    request = _build_online_image_edits_request(server.model, num_images)
    if not max_multimodal_image_inputs or num_images <= max_multimodal_image_inputs:
        response = client.send_images_edits_http_request(request)[0]
        assert response.success, response.error_message
        assert isinstance(response.json_body, dict)
        assert_images_generations_response(
            response.json_body,
            {"json": request["data"]},
        )
    else:
        err_message = (
            "Only a single image is supported by this model."
            if max_multimodal_image_inputs == 1
            else f"At most {max_multimodal_image_inputs} images are supported"
        )
        client.send_images_edits_http_request(
            request,
            err_code=400,
            err_message=err_message,
        )


def run_online_determinism(
    server: OmniServer, client: OnlineOmniClient, task_type: ModelTasks, model_type: ModelTypeMarker
):
    """Checks for determinism through the server, dispatching by task type.

    Video is skipped online only: send_video_diffusion_request returns encoded
    video bytes, not a frame-level array, and re-encoding the same content
    isn't guaranteed to be byte-identical even for deterministic generation,
    so a reliable check isn't possible with what's implemented here. The
    offline determinism check (run_determinism) does cover
    video, since it has direct access to the raw frame arrays.
    """
    if task_type == ModelTasks.TEXT_TO_TEXT:
        assert _run_online_text(server, client) == _run_online_text(server, client)
    elif task_type == ModelTasks.TEXT_TO_AUDIO:
        validate_audio_determinism(
            _run_online_audio(server, client, model_type), _run_online_audio(server, client, model_type)
        )
    elif task_type == ModelTasks.TEXT_TO_IMAGE:
        validate_image_gen_determinism(
            get_online_images(_run_online_t2i(server, client)),
            get_online_images(_run_online_t2i(server, client)),
        )
    elif task_type == ModelTasks.IMAGE_TO_IMAGE:
        validate_image_gen_determinism(
            get_online_images(_run_online_i2i(server, client)),
            get_online_images(_run_online_i2i(server, client)),
        )
    elif task_type in (ModelTasks.TEXT_TO_VIDEO, ModelTasks.IMAGE_TO_VIDEO):
        pytest.skip(f"Online determinism isn't supported for {task_type}.")
    else:
        raise ValueError(f"Task type {task_type} is not yet supported for determinism checks")


def run_online_multi_output(server: OmniServer, client: OnlineOmniClient, task_type: ModelTasks):
    """Checks for multi-output through the server, dispatching by task type.

    Video is skipped online only: send_video_diffusion_request explicitly
    disallows more than one request/output per call. The offline multi-output
    check (run_multi_output) does cover video, since
    Omni.generate() supports num_outputs_per_prompt directly.
    """
    if task_type == ModelTasks.TEXT_TO_AUDIO:
        pytest.skip("Multi-output audio generation is not yet supported.")
    elif task_type == ModelTasks.TEXT_TO_TEXT:
        _run_online_text(server, client, n=2)
    elif task_type == ModelTasks.TEXT_TO_IMAGE:
        validate_images(
            get_online_images(_run_online_t2i(server, client, extra_body=MULTI_IMAGE_GEN_EXTRA_BODY)),
            expected_n=2,
        )
    elif task_type == ModelTasks.IMAGE_TO_IMAGE:
        validate_images(
            get_online_images(_run_online_i2i(server, client, extra_body=MULTI_IMAGE_GEN_EXTRA_BODY)),
            expected_n=2,
        )
    elif task_type in (ModelTasks.TEXT_TO_VIDEO, ModelTasks.IMAGE_TO_VIDEO):
        pytest.skip(f"Online multi-output isn't supported for {task_type}.")
    else:
        raise ValueError(f"Task type {task_type} is not yet supported for multi-output checks")


def run_online_text_to_video(server: OmniServer, client: OnlineOmniClient, _model_name: str):
    """Run and validate a text to video request through the server."""
    get_online_videos(_run_online_t2v(server, client))


def run_online_image_to_video(server: OmniServer, client: OnlineOmniClient, _model_name: str):
    """Run and validate an image to video request through the server."""
    get_online_videos(_run_online_i2v(server, client))


def _run_online_text(server: OmniServer, client: OnlineOmniClient, n: int = 1):
    # send_omni_request retains only the last text choice.
    params = MULTI_TEXT_PARAMS if n > 1 else TEXT_PARAMS
    response = client.client.chat.completions.create(
        model=server.model,
        messages=dummy_messages_from_mix_data(content_text=OMNI_TEXT_PROMPT),
        modalities=["text"],
        max_completion_tokens=params.max_tokens,
        temperature=params.temperature,
        n=n,
    )
    assert response.usage and response.usage.completion_tokens
    validate_text_choices(response.choices, n)
    texts = [choice.message.content for choice in response.choices]
    assert all(text is not None for text in texts)
    return texts


def run_online_text_to_text(server: OmniServer, client: OnlineOmniClient, _model_name: str):
    _run_online_text(server, client)


TASK_RUNNERS: dict[ModelTasks, TaskRunner] = {
    ModelTasks.TEXT_TO_TEXT: TaskRunner(run_text_to_text, run_online_text_to_text),
    ModelTasks.TEXT_TO_IMAGE: TaskRunner(run_text_to_image, run_online_text_to_image),
    ModelTasks.IMAGE_TO_IMAGE: TaskRunner(run_image_to_image, run_online_image_to_image),
    ModelTasks.TEXT_TO_VIDEO: TaskRunner(run_text_to_video, run_online_text_to_video),
    ModelTasks.IMAGE_TO_VIDEO: TaskRunner(run_image_to_video, run_online_image_to_video),
    ModelTasks.TEXT_TO_AUDIO: TaskRunner(run_text_to_audio, run_online_text_to_audio),
}
