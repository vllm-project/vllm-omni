# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for output modality validation in chat completions.

Covers:
- #4719: unsupported modality must return an error, not empty choices
- Single-stage diffusion text-output path must remain accessible
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.renderers.params import ChatParams
from vllm.renderers.types import ChatTemplateConfig
from vllm.sampling_params import RequestOutputKind, SamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_serving_chat(output_modalities: list[str], stage_configs=None):
    """Build a minimal OmniOpenAIServingChat with mocked internals."""
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    instance = object.__new__(OmniOpenAIServingChat)
    instance.engine_client = SimpleNamespace(
        output_modalities=output_modalities,
        errored=False,
        stage_configs=stage_configs or [],
        resolve_entry_stage_id=lambda input_modalities: 0,
    )
    instance._diffusion_mode = False
    instance.models = MagicMock()
    instance.models.model_name.return_value = "test-model"
    instance.enable_prompt_tokens_details = False

    renderer = MagicMock()
    renderer.get_tokenizer.return_value = MagicMock()
    # Upstream moved the startup chat-template settings onto the renderer's
    # ChatTemplateConfig; OmniOpenAIServingChat reads them back from there.
    renderer.chat_template_config = ChatTemplateConfig(
        chat_template=None,
        chat_template_content_format="auto",
        trust_request_chat_template=True,
    )
    instance.renderer = renderer
    instance.online_renderer = MagicMock()
    instance.online_renderer.validate_chat_template.return_value = None

    instance.parser_cls = None
    instance.use_harmony = False
    instance.default_chat_template_kwargs = {}
    instance.enable_auto_tools = False
    instance.exclude_tools_when_tool_choice_none = False
    instance._check_model = AsyncMock(return_value=None)
    return instance


def _make_request(modalities):
    """Build a ChatCompletionRequest with the given modalities."""
    req = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
    )
    req.modalities = modalities
    return req


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_modalities", "client_template_modalities"),
    [
        (["text"], ["audio"]),
        (["text", "audio"], ["text"]),
        (None, ["text"]),
    ],
)
async def test_preprocess_chat_owns_output_modalities_template_kwarg(
    mocker,
    request_modalities,
    client_template_modalities,
):
    """The public modalities field, not template kwargs, selects the model task."""
    renderer = await _preprocess_chat(mocker, request_modalities, client_template_modalities)
    rendered_chat_params = renderer.render_chat_async.call_args.args[1]
    assert rendered_chat_params.chat_template_kwargs["vllm_omni_output_modalities"] == request_modalities


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inline", "content", "use_sync"),
    [
        (False, "hello", False),
        (True, "hello", True),
        (True, [{"type": "text", "text": "x" * 2048}], True),
        (True, "x" * 2049, False),
        (True, [{"type": "image_url", "image_url": {"url": "example"}}], False),
    ],
)
async def test_preprocess_chat_inline_short_text(mocker, inline, content, use_sync):
    renderer = await _preprocess_chat(mocker, ["text"], None, inline=inline, content=content)
    selected = renderer.render_chat if use_sync else renderer.render_chat_async
    assert renderer.render_chat_async.await_count == int(not use_sync)
    assert renderer.render_chat.call_count == int(use_sync)
    assert selected.call_args.kwargs["prompt_extras"]["cache_salt"] == "isolated"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("profile", "inline"),
    [
        ("minicpmo_4_5_turn", True),
        ("minicpmo_4_5", False),
        ("sage_interaction_turn", False),
        ("realtime_venus_omni_turn", False),
    ],
)
async def test_cuda_tts_render_from_deploy(mocker, monkeypatch, profile, inline):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy, resolve_deploy_yaml
    from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    path = get_deploy_config_path(f"{profile}.yaml")
    deploy = load_deploy_config(path)
    thinker = merge_pipeline_deploy(resolve_pipeline_config(deploy.pipeline), deploy)[0]
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path))
    connector = get_stage_connector_spec(transfer, stage_id=0, async_chunk=deploy.async_chunk)
    renderer = await _preprocess_chat(
        mocker,
        ["text", "audio"],
        None,
        mode=thinker.session_mode,
        connector=connector,
        additional_config=thinker.yaml_engine_args.get("additional_config"),
        options={"use_tts_template": True, "enable_thinking": False},
    )
    assert renderer.render_chat.call_count == int(inline)
    assert renderer.render_chat_async.await_count == int(not inline)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "inline", "options"),
    [
        ("duplex", None, {"use_tts_template": True}),
        ("turn", False, {"use_tts_template": True}),
        ("turn", None, {"use_tts_template": True, "extra": "x"}),
        ("turn", None, {"use_tts_template": True, "enable_thinking": "yes"}),
    ],
)
async def test_tts_render_fallback(mocker, mode, inline, options):
    renderer = await _preprocess_chat(
        mocker,
        ["text", "audio"],
        None,
        inline=inline,
        additional_config={"inline_tts_template": True},
        options=options,
        mode=mode,
    )
    renderer.render_chat_async.assert_awaited_once()


async def _preprocess_chat(
    mocker,
    request_modalities,
    client_template_modalities,
    *,
    inline=False,
    content="hello",
    additional_config=None,
    connector=None,
    options=None,
    mode="turn",
):
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    serving = object.__new__(OmniOpenAIServingChat)
    serving.model_config = mocker.Mock()
    serving.model_config.multimodal_config = None
    mocker.patch.object(serving, "_needs_multistage_multimodal_split", return_value=False)
    mocker.patch.object(serving, "_attach_minicpmo45_reference_audio", new=mocker.AsyncMock())
    mocker.patch.object(serving, "_attach_ming3_reference_audio", new=mocker.AsyncMock())
    mocker.patch.object(serving, "_get_supported_speakers", return_value=[])

    renderer = mocker.Mock()
    renderer.tokenizer = None
    renderer.get_tokenizer.return_value = mocker.Mock()
    renderer.render_chat_async = mocker.AsyncMock(return_value=([[]], [{}]))
    # Upstream resolves startup defaults (template, content format, default
    # template kwargs) inside BaseRenderer.resolve_chat_params; mirror the
    # no-config branch so the stub returns real ChatParams.
    renderer.resolve_chat_params = lambda params, **kwargs: params.with_defaults(
        kwargs.get("template_kwargs"),
        default_mm_processor_kwargs=kwargs.get("mm_processor_kwargs"),
    )
    renderer.render_chat.return_value = ([[]], [{}])
    serving.model_config.session_mode = mode
    mocker.patch("vllm_omni.entrypoints.openai.serving_chat.current_omni_platform.is_cuda", return_value=True)
    extra = {} if inline is None else {"inline_short_text": inline}
    serving.model_config.stage_connector_config = connector if connector is not None else {"extra": extra}
    serving.engine_client = SimpleNamespace(vllm_config=SimpleNamespace(additional_config=additional_config or {}))

    chat_params = ChatParams(chat_template_kwargs={"vllm_omni_output_modalities": client_template_modalities})
    request = mocker.Mock(spec=ChatCompletionRequest)
    request.messages = [{"role": "user", "content": content}]
    request.modalities = request_modalities
    request.mm_processor_kwargs = None
    request.cache_salt = "isolated"
    request.chat_template = None
    request.chat_template_kwargs = options
    mocker.patch.object(serving, "_chat_reference_audio_key", return_value="ref")
    request.tool_choice = None
    request.additional_information = None
    request.voice = None
    request.speaker = None
    request.language = None
    request.instructions = None
    request.build_tok_params.return_value = mocker.sentinel.tok_params
    request.build_chat_params.return_value = chat_params

    await serving._preprocess_chat(
        request,
        request.messages,
        default_template=None,
        default_template_content_format="auto",
        default_template_kwargs={"vllm_omni_output_modalities": client_template_modalities},
        renderer=renderer,
    )
    return renderer


@pytest.mark.asyncio
@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize(
    "modalities", [{}, {"modalities": None}, {"modalities": ["text", "audio"]}, {"modalities": ["text"]}]
)
async def test_ming3_resolved_modalities_reach_output_kind_correction(mocker, async_chunk, modalities):
    serving = _make_serving_chat(
        ["text", "audio"],
        stage_configs=[
            {
                "engine_args": {"model_arch": "BailingMoeV3AudioForConditionalGeneration", "model_stage": "thinker"},
                "connector_config": {"async_chunk": async_chunk},
            },
            {"engine_args": {"model_arch": "BailingTalker2", "model_stage": "ming3_tts"}},
        ],
    )
    mocker.patch.object(serving, "_maybe_get_adapters", return_value=None)
    mocker.patch.object(serving, "_preprocess_chat", new=mocker.AsyncMock(return_value=([], [{}])))
    mocker.patch.object(
        serving, "_build_sampling_params_list_from_request", return_value=[SamplingParams(), SamplingParams()]
    )
    serving.request_logger = None
    mocker.patch.object(serving, "chat_completion_stream_generator", return_value="stream")
    serving.engine_client.generate = mocker.Mock()
    request = ChatCompletionRequest(
        model="test-model", messages=[{"role": "user", "content": "hello"}], stream=True, **modalities
    )

    assert await serving._create_chat_completion(request) == "stream"

    params = serving.engine_client.generate.call_args.kwargs["sampling_params_list"]
    assert request.modalities == (modalities.get("modalities") or ["text", "audio"])
    assert params[0].output_kind is (
        RequestOutputKind.FINAL_ONLY if "audio" in request.modalities and not async_chunk else RequestOutputKind.DELTA
    )
    assert params[1].output_kind is RequestOutputKind.DELTA


@pytest.mark.asyncio
async def test_unsupported_modality_returns_error():
    """#4719: requesting 'video' on a text/audio model must return an error."""
    serving = _make_serving_chat(["text", "audio"])
    request = _make_request(["video"])

    with patch.object(serving, "_preprocess_chat", new_callable=AsyncMock, return_value=([], [{}])):
        result = await serving._create_chat_completion(request)

    assert isinstance(result, ErrorResponse)
    assert "video" in result.error.message
    assert "Unsupported" in result.error.message


@pytest.mark.asyncio
async def test_supported_modality_passes_validation():
    """Requesting a supported modality must not trigger an error."""
    serving = _make_serving_chat(["text", "audio"])
    request = _make_request(["text"])

    with patch.object(serving, "_preprocess_chat", new_callable=AsyncMock, return_value=([], [{}])):
        try:
            result = await serving._create_chat_completion(request)
        except (AttributeError, TypeError):
            return

    assert not isinstance(result, ErrorResponse)


@pytest.mark.asyncio
async def test_invalid_modalities_type_returns_error():
    """Modalities must be a list of strings."""
    serving = _make_serving_chat(["text", "audio"])
    request = _make_request("audio")  # bare string, not a list

    with patch.object(serving, "_preprocess_chat", new_callable=AsyncMock, return_value=([], [{}])):
        result = await serving._create_chat_completion(request)

    assert isinstance(result, ErrorResponse)
    assert "list of strings" in result.error.message


@pytest.mark.asyncio
async def test_modalities_with_non_string_element_returns_error():
    """Modalities list with non-string elements must be rejected."""
    serving = _make_serving_chat(["text", "audio"])
    request = _make_request(["text", 123])

    with patch.object(serving, "_preprocess_chat", new_callable=AsyncMock, return_value=([], [{}])):
        result = await serving._create_chat_completion(request)

    assert isinstance(result, ErrorResponse)
    assert "list of strings" in result.error.message


@pytest.mark.asyncio
async def test_single_stage_diffusion_allows_text_modality():
    """Single-stage diffusion engines that advertise 'image' must also accept 'text'."""
    stage_configs = [SimpleNamespace(stage_type="diffusion", is_comprehension=False)]
    serving = _make_serving_chat(["image"], stage_configs=stage_configs)
    request = _make_request(["text"])

    with patch.object(serving, "_preprocess_chat", new_callable=AsyncMock, return_value=([], [{}])):
        try:
            result = await serving._create_chat_completion(request)
        except (AttributeError, TypeError):
            return

    assert not isinstance(result, ErrorResponse)


@pytest.mark.asyncio
async def test_single_stage_diffusion_rejects_unsupported_modality():
    """Single-stage diffusion must still reject truly unsupported modalities."""
    stage_configs = [SimpleNamespace(stage_type="diffusion", is_comprehension=False)]
    serving = _make_serving_chat(["image"], stage_configs=stage_configs)
    request = _make_request(["video"])

    with patch.object(serving, "_preprocess_chat", new_callable=AsyncMock, return_value=([], [{}])):
        result = await serving._create_chat_completion(request)

    assert isinstance(result, ErrorResponse)
    assert "video" in result.error.message
