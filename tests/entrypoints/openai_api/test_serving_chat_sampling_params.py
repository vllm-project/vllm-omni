# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Unit tests for OmniOpenAIServingChat sampling params handling.

Tests that standard OpenAI API parameters (max_tokens, temperature, etc.)
are correctly applied to the comprehension stage while preserving YAML defaults.
"""

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pytest_mock import MockerFixture
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from tests.helpers.serving_chat import build_serving_chat
from vllm_omni.entrypoints.openai.stage_params import to_sampling_params_list
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def mock_engine_client(mocker: MockerFixture):
    engine = mocker.MagicMock()
    engine.stage_configs = [
        SimpleNamespace(is_comprehension=True, model_stage="comprehension"),
        SimpleNamespace(is_comprehension=False, model_stage="other"),
    ]
    engine.default_sampling_params_list = [
        SamplingParams(temperature=0.4, top_p=0.9, top_k=1, max_tokens=4353, seed=42, repetition_penalty=1.05),
        SamplingParams(temperature=0.9, top_k=50, max_tokens=4096, seed=42),
    ]
    return engine


def test_serving_boundary_normalizes_declared_root_and_nested_extras(mock_engine_client):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    serving_chat._diffusion_extra_body_params = frozenset({"cfg_text_scale", "negative_prompt"})
    request = ChatCompletionRequest(
        model="test",
        messages=[],
        modalities=["image"],
        num_inference_steps=7,
        quality="high",
        size="768x512",
        negative_prompt="avoid blur",
        lora={"name": "adapter"},
        cfg_text_scale=7.0,
        extra_body={"extra_args": {"sample_solver": "euler"}},
    )

    normalized_extra_args, diffusion_request_args = serving_chat._normalize_diffusion_request_args(request)

    assert normalized_extra_args == {
        "cfg_text_scale": 7.0,
        "sample_solver": "euler",
    }
    assert diffusion_request_args["cfg_text_scale"] == 7.0
    assert diffusion_request_args["num_inference_steps"] == 7
    assert diffusion_request_args["quality"] == "high"
    assert diffusion_request_args["size"] == "768x512"
    assert diffusion_request_args["negative_prompt"] == "avoid blur"
    assert diffusion_request_args["lora"] == {"name": "adapter"}
    assert diffusion_request_args["modalities"] == ["image"]


def test_unknown_root_extra_does_not_claim_canonical_extra(mock_engine_client):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    serving_chat._diffusion_extra_body_params = frozenset()
    request = ChatCompletionRequest(
        model="test",
        messages=[],
        pipeline_option="ignored-root-value",
        extra_args={"pipeline_option": "canonical-value"},
    )

    normalized_extra_args, diffusion_request_args = serving_chat._normalize_diffusion_request_args(request)

    assert normalized_extra_args == {
        "pipeline_option": "canonical-value",
    }
    assert "pipeline_option" not in diffusion_request_args


def test_serving_boundary_rejects_invalid_quality(mock_engine_client):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    serving_chat._diffusion_extra_body_params = frozenset()
    request = ChatCompletionRequest(
        model="test",
        messages=[],
        modalities=["image"],
        quality="medium",
    )

    with pytest.raises(ValueError, match="quality must be one of"):
        serving_chat._normalize_diffusion_request_args(request)


def test_unregistered_cfg_scale_aliases_common_true_cfg_scale(mock_engine_client):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    serving_chat._diffusion_extra_body_params = frozenset()
    request = ChatCompletionRequest(
        model="test",
        messages=[],
        cfg_scale=7.0,
    )

    normalized_extra_args, diffusion_request_args = serving_chat._normalize_diffusion_request_args(request)

    assert normalized_extra_args == {}
    assert diffusion_request_args == {"true_cfg_scale": 7.0}


@pytest.mark.parametrize(
    ("registered", "request_kwargs"),
    [
        ({"cfg_scale"}, {"cfg_scale": 7.0, "extra_args": {"cfg_scale": 8.0}}),
        (set(), {"cfg_scale": 7.0, "true_cfg_scale": 2.0}),
    ],
    ids=["registered-model-extra", "unregistered-common-alias"],
)
def test_cfg_scale_owner_conflicts_are_rejected(mock_engine_client, registered, request_kwargs):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    serving_chat._diffusion_extra_body_params = frozenset(registered)
    request = ChatCompletionRequest(model="test", messages=[], **request_kwargs)

    with pytest.raises(ValueError, match="provided more than once"):
        serving_chat._normalize_diffusion_request_args(request)


@pytest.mark.parametrize("diffusion_mode", [True, False], ids=["pure", "mixed"])
def test_duplicate_extras_return_the_same_bad_request_before_dispatch(
    mock_engine_client,
    mocker: MockerFixture,
    diffusion_mode: bool,
):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    serving_chat._diffusion_mode = diffusion_mode
    serving_chat._diffusion_extra_body_params = frozenset({"sample_solver"})
    serving_chat.engine_client.stage_configs = [SimpleNamespace(stage_type="diffusion")]
    check_model = mocker.patch.object(serving_chat, "_check_model", new=mocker.AsyncMock())
    pure_dispatch = mocker.patch.object(
        serving_chat,
        "_create_diffusion_chat_completion",
        new=mocker.AsyncMock(),
    )
    request = ChatCompletionRequest(
        model="test",
        messages=[],
        sample_solver="euler",
        extra_args={"sample_solver": "ddim"},
    )

    response = asyncio.run(serving_chat._create_chat_completion(request))

    assert response.error.code == 400
    assert response.error.message == (
        'Diffusion request parameters were provided more than once: "sample_solver": '
        "request.sample_solver, request.extra_args.sample_solver."
    )
    check_model.assert_not_awaited()
    pure_dispatch.assert_not_awaited()


@pytest.mark.parametrize(
    ("diffusion_mode", "request_kwargs", "fields"),
    [
        (True, {"num_inference_steps": 100000, "extra_body": {"seed": 2**70}}, ("num_inference_steps", "seed")),
        (False, {"num_inference_steps": 100000, "extra_body": {"seed": 2**70}}, ("num_inference_steps", "seed")),
        (
            False,
            {"sampling_params_list": [{}, {"num_inference_steps": 100000, "seed": 2**70}]},
            ("num_inference_steps", "seed"),
        ),
        (False, {"sampling_params_list": [{}, {"num_outputs_per_prompt": None}]}, ("num_outputs_per_prompt",)),
    ],
    ids=["pure", "mixed", "mixed-stage-params", "mixed-stage-null"],
)
def test_out_of_range_common_args_return_bad_request_before_dispatch(
    mock_engine_client,
    mocker: MockerFixture,
    diffusion_mode: bool,
    request_kwargs: dict[str, Any],
    fields: tuple[str, ...],
):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    serving_chat._diffusion_mode = diffusion_mode
    serving_chat._diffusion_extra_body_params = frozenset()
    mock_engine_client.stage_configs = [SimpleNamespace(stage_type="llm"), SimpleNamespace(stage_type="diffusion")]
    if diffusion_mode:
        serving_chat.engine_client = None
    check_model = mocker.patch.object(serving_chat, "_check_model", new=mocker.AsyncMock())
    pure_dispatch = mocker.patch.object(
        serving_chat,
        "_create_diffusion_chat_completion",
        new=mocker.AsyncMock(),
    )
    request = ChatCompletionRequest(
        model="test",
        messages=[],
        modalities=["image"],
        **request_kwargs,
    )

    response = asyncio.run(serving_chat._create_chat_completion(request))

    assert response.error.code == 400
    for name in fields:
        assert name in response.error.message
    check_model.assert_not_awaited()
    pure_dispatch.assert_not_awaited()


@pytest.fixture
def mixed_chat(mock_engine_client, mocker: MockerFixture):
    mock_engine_client.stage_configs = [
        SimpleNamespace(stage_type="llm", is_comprehension=True),
        SimpleNamespace(stage_type="diffusion", is_comprehension=False),
    ]
    mock_engine_client.errored = False
    mock_engine_client.renderer = SimpleNamespace(get_tokenizer=lambda: object(), tokenizer=None)
    serving_chat = build_serving_chat(
        engine_client=mock_engine_client,
        models=SimpleNamespace(model_name=lambda _: "test"),
        online_renderer=SimpleNamespace(validate_chat_template=lambda **_: None),
        trust_request_chat_template=True,
    )
    serving_chat._diffusion_extra_body_params = frozenset()
    mocker.patch.multiple(
        serving_chat,
        _check_model=mocker.AsyncMock(return_value=None),
        _maybe_get_adapters=mocker.Mock(return_value=None),
        _effective_chat_template_kwargs=mocker.Mock(return_value={}),
        _preprocess_chat=mocker.AsyncMock(return_value=([], [{"prompt": "raw"}])),
        _base_request_id=mocker.Mock(return_value="test"),
        _log_inputs=mocker.Mock(),
        chat_completion_full_generator=mocker.AsyncMock(return_value="done"),
    )
    return serving_chat


@pytest.mark.parametrize("sampling_params_list", [1, True, None])
def test_mixed_chat_rejects_non_list_sampling_params_list(mock_engine_client, mixed_chat, sampling_params_list: object):
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "prompt"}],
        sampling_params_list=sampling_params_list,
    )

    response = asyncio.run(mixed_chat._create_chat_completion(request))

    assert response.error.code == 400
    assert response.error.message == "sampling_params_list must be a list."
    mock_engine_client.generate.assert_not_called()


def test_pure_consumer_preserves_defaults_and_separate_cfg_owners(mock_engine_client, mocker: MockerFixture):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    captured: dict[str, object] = {}

    async def generate(**kwargs):
        captured.update(kwargs)
        if False:
            yield None

    serving_chat._diffusion_model_name = "test"
    serving_chat._diffusion_engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="diffusion")],
        default_sampling_params_list=[
            OmniDiffusionSamplingParams(extra_args={"solver": "euler", "stage_default": True}),
        ],
        generate=generate,
    )
    serving_chat._diffusion_mode = True
    serving_chat._diffusion_extra_body_params = frozenset({"cfg_scale"})
    serving_chat._extract_diffusion_prompt_and_media = mocker.Mock(return_value=("prompt", [], [], []))
    request = ChatCompletionRequest(
        model="test",
        messages=[],
        modalities=["image"],
        num_inference_steps=7,
        size="768x512",
        negative_prompt="avoid blur",
        cfg_scale=7.0,
        true_cfg_scale=2.0,
        quality="high",
        extra_body={"extra_args": {"solver": "ddim"}},
        watermarking=False,
    )

    response = asyncio.run(serving_chat._create_chat_completion(request))

    (sampling_params,) = cast(list[OmniDiffusionSamplingParams], captured["sampling_params_list"])
    assert sampling_params.extra_args == {
        "cfg_scale": 7.0,
        "solver": "ddim",
        "stage_default": True,
    }
    assert sampling_params.true_cfg_scale == 2.0
    assert sampling_params.num_inference_steps == 7
    assert sampling_params.quality == "high"
    assert (sampling_params.height, sampling_params.width) == (512, 768)
    assert cast(dict[str, str], captured["prompt"])["negative_prompt"] == "avoid blur"
    assert captured["watermarking"] is False
    assert response.error.message == "No output generated from AsyncOmni"


@pytest.mark.parametrize(
    ("seed_fields", "expected_seed"),
    [
        ({}, 52),
        ({"seed": 0}, 0),
        ({"seed": 42}, 42),
        ({"extra_body": {"seed": 0, "extra_args": {"solver": "euler"}}}, 0),
        ({"extra_body": {"seed": None, "extra_args": {"solver": "euler"}}}, 52),
        ({"seed": 42, "sampling_params_list": [{}]}, 42),
        ({"seed": 42, "sampling_params_list": [{}, {"num_inference_steps": 5}]}, 42),
        ({"seed": 42, "sampling_params_list": [{}, {"seed": 0}]}, 0),
    ],
    ids=[
        "omitted",
        "zero",
        "explicit",
        "nested-zero",
        "nested-null",
        "omitted-stage",
        "partial-stage",
        "stage-override",
    ],
)
def test_mixed_consumer_keeps_root_common_args_with_nested_extras(
    mock_engine_client, mixed_chat, mocker, seed_fields, expected_seed
):
    mock_engine_client.default_sampling_params_list = [
        SamplingParams(),
        OmniDiffusionSamplingParams(seed=52),
    ]
    mock_engine_client.output_modalities = ["image"]
    mixed_chat._diffusion_mode = False
    mocker.patch.object(mixed_chat, "_extract_diffusion_prompt_and_images_from_messages", return_value=("prompt", []))
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "prompt"}],
        modalities=["image"],
        num_inference_steps=7,
        size="768x512",
        negative_prompt="avoid blur",
        **{"extra_body": {"extra_args": {"solver": "euler"}}, **seed_fields},
    )

    assert asyncio.run(mixed_chat._create_chat_completion(request)) == "done"

    captured = mock_engine_client.generate.call_args.kwargs
    sampling_params_list = cast(list[SamplingParams | OmniDiffusionSamplingParams], captured["sampling_params_list"])
    assert sampling_params_list[0].extra_args == {"target_h": 512, "target_w": 768}
    diffusion_params = sampling_params_list[1]
    assert isinstance(diffusion_params, OmniDiffusionSamplingParams)
    assert diffusion_params.num_inference_steps == 7
    assert diffusion_params.seed == expected_seed
    assert mock_engine_client.default_sampling_params_list[1].seed == 52
    assert diffusion_params.quality is None
    assert (diffusion_params.height, diffusion_params.width) == (512, 768)
    assert diffusion_params.extra_args == {"solver": "euler"}
    assert cast(dict[str, str], captured["prompt"])["negative_prompt"] == "avoid blur"


def test_text_only_request_reaches_engine_with_comprehension_task_mode(mock_engine_client, mixed_chat):
    """Exercise the production chat path, not only the tagging helper."""
    mock_engine_client.default_sampling_params_list = [
        SamplingParams(),
        OmniDiffusionSamplingParams(),
    ]
    mock_engine_client.output_modalities = ["text", "image"]
    mixed_chat._diffusion_mode = False
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "describe this image"}],
        modalities=["text"],
        watermarking=False,
    )

    assert asyncio.run(mixed_chat._create_chat_completion(request)) == "done"

    captured = mock_engine_client.generate.call_args.kwargs
    sampling_params_list = cast(list[Any], captured["sampling_params_list"])
    assert sampling_params_list[0].extra_args == {"ar_task_mode": "comprehension"}
    assert sampling_params_list[1].extra_args == {}
    assert captured["output_modalities"] == ["text"]
    assert captured["watermarking"] is False


def test_openai_sampling_fields_contains_expected_fields():
    """Test that _OPENAI_SAMPLING_FIELDS contains all expected OpenAI params."""
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    expected_fields = {
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "min_tokens",
        "seed",
        "ignore_eos",
        "stop",
        "stop_token_ids",
        "frequency_penalty",
        "presence_penalty",
        "n",
    }
    assert OmniOpenAIServingChat._OPENAI_SAMPLING_FIELDS == expected_fields


# =============================================================================
# Tests for _build_sampling_params_list_from_request
# =============================================================================


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"temperature": 0.8},
        {"top_p": 0.95},
        {"max_tokens": 100},
        {"seed": 123},
        {"frequency_penalty": 0.5},
        {"presence_penalty": 0.3},
        {"n": 3},
        {"max_tokens": 200, "temperature": 0.7, "top_p": 0.85, "seed": 999},
    ],
    ids=["defaults", "temperature", "top-p", "max-tokens", "seed", "frequency", "presence", "n", "combined"],
)
def test_chat_request_overrides_only_comprehension_stage(mock_engine_client, overrides):
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], **overrides)
    first, other = serving_chat._build_sampling_params_list_from_request(request)

    defaults = {
        "temperature": 0.4,
        "top_p": 0.9,
        "top_k": 1,
        "max_tokens": 4353,
        "seed": 42,
        "repetition_penalty": 1.05,
    }
    for field, value in (defaults | overrides).items():
        assert getattr(first, field) == value
    assert other is not mock_engine_client.default_sampling_params_list[1]
    assert (other.temperature, other.top_k, other.max_tokens, other.seed) == (0.9, 50, 4096, 42)


@pytest.mark.parametrize(
    "request_overrides, expected_overrides",
    [
        ({}, {}),
        ({"stop": []}, {}),
        ({"stop": ["\n"]}, {"stop": ["\n"]}),
        ({"stop_token_ids": []}, {}),
        ({"stop_token_ids": [100]}, {"stop_token_ids": [100]}),
        ({"stop": [], "stop_token_ids": []}, {}),
        (
            {"temperature": 0.9, "stop": [], "stop_token_ids": [100, 200]},
            {"temperature": 0.9, "stop_token_ids": [100, 200]},
        ),
        ({"temperature": None, "seed": None}, {}),
    ],
)
def test_request_sampling_overrides_preserve_deploy_defaults(mock_engine_client, request_overrides, expected_overrides):
    defaults = {
        "temperature": 0.5,
        "max_tokens": 100,
        "seed": 42,
        "stop": ["<|end|>"],
        "stop_token_ids": [2, 32000],
    }
    _set_raw_sampling_defaults(mock_engine_client, defaults)
    serving_chat = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], **request_overrides)

    result = serving_chat._build_sampling_params_list_from_request(request)[0]

    for field, value in (defaults | expected_overrides).items():
        assert getattr(result, field) == value
    original = mock_engine_client.default_sampling_params_list[0]
    assert result is not original
    result.stop.append("result-only")
    result.stop_token_ids.append(999)
    assert defaults["stop"] == original.stop == ["<|end|>"]
    assert defaults["stop_token_ids"] == original.stop_token_ids == [2, 32000]


@pytest.mark.parametrize(
    "options,expected",
    [
        ({"logprobs": True}, 0),
        ({"logprobs": True, "top_logprobs": 5}, 5),
        ({"logprobs": False}, None),
    ],
)
def test_chat_logprobs_only_override_comprehension_stage(mock_engine_client, options, expected):
    _set_raw_sampling_defaults(mock_engine_client, {"logprobs": 2})
    chat = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], **options)
    params = chat._build_sampling_params_list_from_request(request)
    assert params[0].logprobs == expected
    assert params[1].logprobs is None
    assert mock_engine_client.default_sampling_params_list[0].logprobs == 2


def test_chat_selected_logprob_ids_and_prompt_cache_policy(mock_engine_client):
    _set_raw_sampling_defaults(mock_engine_client, {})
    chat = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(
        model="test", messages=[], logprobs=True, logprob_token_ids=[11, 12], prompt_logprobs=1
    )
    params = chat._build_sampling_params_list_from_request(request)[0]
    assert params.logprob_token_ids == [11, 12]
    assert params.prompt_logprobs == 1
    assert params.skip_reading_prefix_cache


def test_empty_stop_lists_without_deploy_filters(mock_engine_client):
    chat = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], stop=[], stop_token_ids=[])
    first = chat._build_sampling_params_list_from_request(request)[0]
    assert first.stop == []
    assert first.stop_token_ids == []


def test_to_sampling_params_list_pads_missing_tail_stage_with_defaults(mocker: MockerFixture):
    """AURA callers may pass 3 semantic model params for a 4-stage engine pipeline."""
    default_params = [
        SamplingParams(max_tokens=10),
        SamplingParams(max_tokens=20),
        SamplingParams(max_tokens=30),
        SamplingParams(max_tokens=40),
    ]
    engine_client = mocker.MagicMock()
    engine_client.stage_configs = [SimpleNamespace(stage_type="llm") for _ in range(4)]
    engine_client.default_sampling_params_list = default_params

    result = to_sampling_params_list(
        engine_client,
        [
            {"max_tokens": 1},
            {"max_tokens": 2},
            {"max_tokens": 3},
        ],
    )

    assert len(result) == 4
    assert [params.max_tokens for params in result] == [1, 2, 3, 40]
    assert result[3] is not default_params[3]


# =============================================================================
# Tests for _get_comprehension_stage_index
# =============================================================================


def test_get_comprehension_stage_index_finds_first_stage(mock_engine_client):
    """Test finding comprehension stage when it's at index 0."""
    instance = build_serving_chat(engine_client=mock_engine_client)

    assert instance._get_comprehension_stage_index() == 0


def test_get_comprehension_stage_index_finds_second_stage(mocker: MockerFixture):
    """Test finding comprehension stage when it's at index 1."""
    other = mocker.MagicMock()
    other.is_comprehension = False
    comprehension = mocker.MagicMock()
    comprehension.is_comprehension = True

    engine_client = mocker.MagicMock()
    engine_client.stage_configs = [other, comprehension]
    instance = build_serving_chat(engine_client=engine_client)

    assert instance._get_comprehension_stage_index() == 1


def test_get_comprehension_stage_index_raises_when_not_found(mocker: MockerFixture):
    """Test that ValueError is raised when no comprehension stage exists."""
    stage1 = mocker.MagicMock()
    stage1.is_comprehension = False
    stage2 = mocker.MagicMock()
    stage2.is_comprehension = False

    engine_client = mocker.MagicMock()
    engine_client.stage_configs = [stage1, stage2]
    instance = build_serving_chat(engine_client=engine_client)

    with pytest.raises(ValueError, match="No comprehension stage"):
        instance._get_comprehension_stage_index()


# =============================================================================
# Tests for _resolve_height_width_from_extra_body
# =============================================================================


@pytest.mark.parametrize(
    ("extra_body", "expected"),
    [
        ({"height": 512, "width": 768}, (512, 768)),
        ({"size": "768x512"}, (512, 768)),
        ({"size": "768X512"}, (512, 768)),
        ({"size": "512x512", "width": 1024}, (512, 512)),
        ({}, (None, None)),
        ({"size": "invalid"}, (None, None)),
    ],
)
def test_resolve_height_width(extra_body, expected):
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    assert OmniOpenAIServingChat._resolve_height_width_from_extra_body(extra_body) == expected


# Tests for _apply_text_chat_ar_task_mode (#6088)


def _tag_request(modalities):
    return SimpleNamespace(modalities=modalities)


def _apply_tag(params, modalities):
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    OmniOpenAIServingChat._apply_text_chat_ar_task_mode(params, _tag_request(modalities))
    return params


@pytest.mark.parametrize("modalities", [[], ["text"]])
def test_text_only_chat_tags_ar_stage_as_comprehension(modalities):
    ar = SamplingParams()
    params = _apply_tag([ar], modalities)
    assert params[0].extra_args == {"ar_task_mode": "comprehension"}


@pytest.mark.parametrize("modalities", [["image"], ["text", "audio"], ["video"]])
def test_non_text_output_request_is_untouched(modalities):
    ar = SamplingParams()
    _apply_tag([ar], modalities)
    assert ar.extra_args is None


def test_diffusion_stage_params_are_untouched():
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    ar = SamplingParams()
    dit = OmniDiffusionSamplingParams()
    dit_extra_before = getattr(dit, "extra_args", None)
    _apply_tag([ar, dit], ["text"])
    assert ar.extra_args == {"ar_task_mode": "comprehension"}
    assert getattr(dit, "extra_args", None) == dit_extra_before


def test_explicit_caller_ar_task_mode_is_preserved():
    ar = SamplingParams(extra_args={"ar_task_mode": "generation"})
    _apply_tag([ar], ["text"])
    assert ar.extra_args["ar_task_mode"] == "generation"


def test_existing_extra_args_are_merged_not_replaced():
    ar = SamplingParams(extra_args={"custom": 1})
    _apply_tag([ar], None)
    assert ar.extra_args == {"custom": 1, "ar_task_mode": "comprehension"}


@pytest.mark.parametrize("token_field", ["max_tokens", "max_completion_tokens"])
def test_partial_stage_params_inherit_request_and_deploy_defaults(mock_engine_client, token_field):
    instance = build_serving_chat(engine_client=mock_engine_client)
    defaults = mock_engine_client.default_sampling_params_list
    defaults[0].extra_args = {"deploy_option": True}
    request = ChatCompletionRequest(model="test", messages=[], temperature=0, **{token_field: 256})

    result = to_sampling_params_list(
        mock_engine_client,
        [{"extra_args": {"no_repeat_ngram_size": 10}}],
        request_overrides=instance._request_sampling_overrides(request),
    )

    assert result[0].max_tokens == 256
    assert result[0].temperature == 0
    assert result[0].repetition_penalty == defaults[0].repetition_penalty
    assert result[0].extra_args == {"deploy_option": True, "no_repeat_ngram_size": 10}
    assert result[1].max_tokens == defaults[1].max_tokens
    assert defaults[0].max_tokens == 4353
    assert defaults[0].extra_args == {"deploy_option": True}


def test_explicit_stage_params_override_top_level_request(mock_engine_client):
    instance = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], max_tokens=256, temperature=0)
    result = to_sampling_params_list(
        mock_engine_client,
        [{"max_tokens": 64, "temperature": 0.7}],
        request_overrides=instance._request_sampling_overrides(request),
    )
    assert result[0].max_tokens == 64
    assert result[0].temperature == 0.7


def test_partial_stage_params_validate_max_tokens(mock_engine_client):
    with pytest.raises(VLLMValidationError):
        to_sampling_params_list(mock_engine_client, [{"max_tokens": 0}])


def test_partial_stage_params_without_request_preserve_yaml_defaults(mock_engine_client):
    result = to_sampling_params_list(mock_engine_client, [{"extra_args": {"no_repeat_ngram_size": 10}}])
    assert result[0].max_tokens == 4353
    assert result[0].temperature == 0.4


def test_max_completion_tokens_takes_precedence(mock_engine_client):
    instance = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], max_tokens=256, max_completion_tokens=512)
    assert instance._build_sampling_params_list_from_request(request)[0].max_tokens == 512


def _set_raw_sampling_defaults(engine, values, layout="typed"):
    stage: Any = SimpleNamespace(stage_type="llm", is_comprehension=True)
    if layout == "typed":
        stage.model_config = SimpleNamespace(default_sampling_params=values)
    elif layout == "legacy":
        stage.default_sampling_params = values
    else:
        stage = {"stage_type": "llm", "is_comprehension": True, "default_sampling_params": values}
    engine.stage_configs[0] = stage
    engine.default_sampling_params_list[0] = SamplingParams(**values)


@pytest.mark.parametrize("layout", ["typed", "legacy", "mapping"])
@pytest.mark.parametrize("prompt_logprobs", [None, 0, 1])
def test_partial_stage_params_recompute_prompt_logprobs_cache_policy(mock_engine_client, layout, prompt_logprobs):
    defaults = {"prompt_logprobs": 1 if prompt_logprobs is None else None}
    _set_raw_sampling_defaults(mock_engine_client, defaults, layout)
    result = to_sampling_params_list(mock_engine_client, [{"prompt_logprobs": prompt_logprobs}])
    assert result[0].skip_reading_prefix_cache is (prompt_logprobs is not None)
    assert mock_engine_client.default_sampling_params_list[0].prompt_logprobs == defaults["prompt_logprobs"]


@pytest.mark.parametrize(
    "deploy_policy,stage_overrides,expected",
    [
        (False, {"prompt_logprobs": 1}, False),
        (True, {"prompt_logprobs": None}, True),
        (False, {"prompt_logprobs": 1, "skip_reading_prefix_cache": None}, True),
        (True, {"prompt_logprobs": 1, "skip_reading_prefix_cache": False}, False),
    ],
)
def test_partial_stage_params_preserve_explicit_cache_policy(
    mock_engine_client, deploy_policy, stage_overrides, expected
):
    defaults = {"skip_reading_prefix_cache": deploy_policy, "extra_args": {"deploy": True}}
    _set_raw_sampling_defaults(mock_engine_client, defaults)
    result = to_sampling_params_list(mock_engine_client, [stage_overrides])
    assert result[0].skip_reading_prefix_cache is expected
    result[0].extra_args["request_only"] = True
    assert defaults == {"skip_reading_prefix_cache": deploy_policy, "extra_args": {"deploy": True}}
    assert mock_engine_client.default_sampling_params_list[0].extra_args == {"deploy": True}


@pytest.mark.parametrize("partial", [[], [{}]])
def test_empty_stage_params_inherit_explicit_request(mock_engine_client, partial):
    instance = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], max_tokens=256, temperature=0)
    result = to_sampling_params_list(
        mock_engine_client, partial, request_overrides=instance._request_sampling_overrides(request)
    )
    assert result[0].max_tokens == 256
    assert result[0].temperature == 0
    assert result[1].max_tokens == 4096


def test_omitted_comprehension_stage_inherits_explicit_request(mock_engine_client):
    mock_engine_client.stage_configs.reverse()
    mock_engine_client.default_sampling_params_list.reverse()
    instance = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], max_tokens=256)
    result = to_sampling_params_list(
        mock_engine_client, [{}], request_overrides=instance._request_sampling_overrides(request)
    )
    assert result[0].max_tokens == 4096
    assert result[1].max_tokens == 256


@pytest.mark.parametrize("with_stage_params", [False, True])
def test_request_sampling_preserves_raw_deploy_filters(mock_engine_client, with_stage_params):
    _set_raw_sampling_defaults(mock_engine_client, {"temperature": 0, "top_p": 0.8, "top_k": 20})
    instance = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], temperature=0.7)
    result = (
        to_sampling_params_list(
            mock_engine_client, [{}], request_overrides=instance._request_sampling_overrides(request)
        )
        if with_stage_params
        else instance._build_sampling_params_list_from_request(request)
    )
    assert result[0].temperature == 0.7
    assert result[0].top_p == 0.8
    assert result[0].top_k == 20


def test_stage_sampling_preserves_diffusion_and_constructed_params(mock_engine_client):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    mock_engine_client.stage_configs[1] = SimpleNamespace(stage_type="diffusion", is_comprehension=False)
    default = OmniDiffusionSamplingParams(height=1024, width=1024, num_inference_steps=9)
    mock_engine_client.default_sampling_params_list[1] = default
    instance = build_serving_chat(engine_client=mock_engine_client)
    explicit = SamplingParams(max_tokens=64)
    request = ChatCompletionRequest(model="test", messages=[], max_tokens=256, seed=99)
    result = to_sampling_params_list(
        mock_engine_client, [explicit, {"height": 512}], request_overrides=instance._request_sampling_overrides(request)
    )
    assert result[0] is explicit
    assert result[0].max_tokens == 64
    assert result[1].height == 512
    assert result[1].width == OmniDiffusionSamplingParams().width
    assert result[1].seed == OmniDiffusionSamplingParams().seed
    omitted = to_sampling_params_list(
        mock_engine_client, [explicit], request_overrides=instance._request_sampling_overrides(request)
    )
    assert omitted[1] is not default
    assert omitted[1].height == 1024
    assert omitted[1].num_inference_steps == 9


def test_omitted_pooling_stage_keeps_parameter_type(mock_engine_client):
    from vllm.pooling_params import PoolingParams

    default = PoolingParams(task="token_classify", requires_token_ids=True)
    mock_engine_client.stage_configs[1] = SimpleNamespace(
        stage_type="llm", is_comprehension=False, model_config=SimpleNamespace(default_sampling_params=None)
    )
    mock_engine_client.default_sampling_params_list[1] = default
    instance = build_serving_chat(engine_client=mock_engine_client)
    request = ChatCompletionRequest(model="test", messages=[], max_tokens=256)
    result = to_sampling_params_list(
        mock_engine_client, [{}], request_overrides=instance._request_sampling_overrides(request)
    )
    assert isinstance(result[1], PoolingParams)
    assert result[1] is not default
    assert result[1].task == "token_classify"
    assert result[1].requires_token_ids is True


@pytest.mark.parametrize(
    "stage_count", [0, 1, 2], ids=["without-stage-configs", "single-stage", "pure-diffusion-multistage"]
)
@pytest.mark.parametrize("explicit", [False, True], ids=["inherit", "override-zero"])
def test_diffusion_chat_inherits_engine_defaults(
    mock_engine_client, mocker: MockerFixture, explicit: bool, stage_count: int
) -> None:
    defaults = [
        OmniDiffusionSamplingParams(
            num_inference_steps=50 - index,
            guidance_scale=3.0 + index,
            true_cfg_scale=2.0 + index,
            seed=42 + index,
            num_outputs_per_prompt=2 + index,
            extra_args={"stage_default": index, "pipeline_option": "keep"},
        )
        for index in range(max(1, stage_count))
    ]
    captured: list[list[OmniDiffusionSamplingParams]] = []

    async def generate(**kwargs):
        captured.append(kwargs["sampling_params_list"])
        if False:
            yield None

    server = build_serving_chat(engine_client=mock_engine_client)
    server._diffusion_model_name = "test"
    server._diffusion_engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="diffusion") for _ in range(stage_count)],
        default_sampling_params_list=defaults,
        generate=generate,
    )
    server._diffusion_mode = True
    server._diffusion_extra_body_params = frozenset()
    server._extract_diffusion_prompt_and_media = mocker.Mock(return_value=("cat", [], [], []))
    for override in (explicit, False):
        request = ChatCompletionRequest(
            model="test",
            messages=[],
            modalities=["image"],
            **(
                {
                    "guidance_scale": 0.0,
                    "true_cfg_scale": 0.0,
                    "seed": 0,
                    "num_outputs_per_prompt": 1,
                    "num_inference_steps": 4,
                    "extra_args": {"pipeline_option": "override"},
                }
                if override
                else {}
            ),
        )
        asyncio.run(server._create_chat_completion(request))
        assert len(captured[-1]) == len(defaults)
        for index, (params, default) in enumerate(zip(captured[-1], defaults)):
            assert params.guidance_scale == (0.0 if override else default.guidance_scale)
            assert params.true_cfg_scale == (0.0 if override else default.true_cfg_scale)
            assert params.num_inference_steps == (4 if override else default.num_inference_steps)
            assert params.seed == (0 if override else default.seed)
            assert params.num_outputs_per_prompt == (1 if override else default.num_outputs_per_prompt)
            assert params.extra_args == {
                "stage_default": index,
                "pipeline_option": "override" if override else "keep",
            }
            params.extra_args["stage_default"] = "mutated"
    for index, default in enumerate(defaults):
        assert default.extra_args == {"stage_default": index, "pipeline_option": "keep"}


def test_diffusion_chat_overrides_leave_non_diffusion_params_unchanged(
    mock_engine_client, mocker: MockerFixture
) -> None:
    llm_defaults = SamplingParams(seed=7)
    diffusion_defaults = OmniDiffusionSamplingParams(extra_args={"stage_default": "keep"})
    captured: list[SamplingParams | OmniDiffusionSamplingParams] = []

    async def generate(**kwargs):
        captured.extend(kwargs["sampling_params_list"])
        if False:
            yield None

    server = build_serving_chat(engine_client=mock_engine_client)
    server._diffusion_model_name = "test"
    server._diffusion_engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="llm"), SimpleNamespace(stage_type="diffusion")],
        default_sampling_params_list=[llm_defaults, diffusion_defaults],
        generate=generate,
    )
    server._extract_diffusion_prompt_and_media = mocker.Mock(
        return_value=("cat", [], ["reference.mp4"], ["reference.wav"])
    )
    asyncio.run(
        server._create_diffusion_chat_completion(
            ChatCompletionRequest(model="test", messages=[]),
            normalized_extra_args={"pipeline_option": "override"},
            diffusion_request_args={"guidance_scale": 0.0, "seed": 0, "num_inference_steps": 4},
        )
    )
    assert len(captured) == 2
    assert captured[0].seed == 7
    assert captured[0].extra_args is None
    assert not hasattr(captured[0], "num_inference_steps")
    assert captured[1].seed == 0
    assert captured[1].guidance_scale == 0.0
    assert captured[1].num_inference_steps == 4
    assert captured[1].extra_args == {
        "stage_default": "keep",
        "pipeline_option": "override",
        "video_path": "reference.mp4",
        "audio_path": "reference.wav",
    }
    assert llm_defaults.extra_args is None
    assert diffusion_defaults.extra_args == {"stage_default": "keep"}


@pytest.mark.parametrize("explicit", [False, True], ids=["inherit", "override-zero"])
def test_multistage_diffusion_preserves_each_stage_defaults(
    mock_engine_client, mocker: MockerFixture, explicit: bool
) -> None:
    diffusion_defaults = [
        OmniDiffusionSamplingParams(guidance_scale=3.0, true_cfg_scale=2.0, seed=42, num_outputs_per_prompt=2),
        OmniDiffusionSamplingParams(guidance_scale=7.0, true_cfg_scale=4.0, seed=43, num_outputs_per_prompt=3),
    ]
    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[SamplingParams(seed=7), *diffusion_defaults],
    )
    server = build_serving_chat(engine_client=mock_engine_client)
    server._diffusion_engine = engine
    mocker.patch.object(server, "_resolve_multistage_model_class_name", return_value=None)
    extra_body = {"guidance_scale": 0.0, "true_cfg_scale": 0.0} if explicit else {}
    _, _, request_params, _ = server._prepare_diffusion_image_request(prompt="cat", extra_body=extra_body)
    _, params = server._build_multistage_generation_inputs(
        engine=engine,
        prompt="cat",
        extra_body=extra_body,
        reference_images=[],
        gen_params=request_params,
    )
    assert params[0].seed == 7
    for stage_params, default in zip(params[1:], diffusion_defaults):
        assert stage_params.guidance_scale == (0.0 if explicit else default.guidance_scale)
        assert stage_params.true_cfg_scale == (0.0 if explicit else default.true_cfg_scale)
        assert stage_params.seed == default.seed
        assert stage_params.num_outputs_per_prompt == default.num_outputs_per_prompt
        assert stage_params is not default


def test_diffusion_chat_lora_parsed_once(mock_engine_client, mocker: MockerFixture) -> None:
    from vllm_omni.entrypoints.openai import utils

    defaults = [OmniDiffusionSamplingParams(), OmniDiffusionSamplingParams()]
    captured: list[OmniDiffusionSamplingParams] = []

    async def generate(**kwargs):
        captured.extend(kwargs["sampling_params_list"])
        if False:
            yield None

    server = build_serving_chat(engine_client=mock_engine_client)
    server._diffusion_model_name = "test"
    server._diffusion_engine = SimpleNamespace(
        stage_configs=[SimpleNamespace(stage_type="diffusion"), SimpleNamespace(stage_type="diffusion")],
        default_sampling_params_list=defaults,
        generate=generate,
    )
    server._extract_diffusion_prompt_and_media = mocker.Mock(return_value=("cat", [], [], []))
    parse_spy = mocker.spy(utils, "parse_lora_request")

    adapter = {"name": "adapter-a", "path": "/tmp/adapter-a", "scale": 0.4}
    asyncio.run(
        server._create_diffusion_chat_completion(
            ChatCompletionRequest(model="test", messages=[]),
            normalized_extra_args={},
            diffusion_request_args={"lora": adapter},
        )
    )
    parse_spy.assert_called_once_with(adapter)
    assert len(captured) == 2
    assert captured[0].lora_request.lora_name == "adapter-a"
    assert captured[1].lora_request.lora_name == "adapter-a"
    assert captured[0].lora_request is not captured[1].lora_request
    assert captured[0].lora_scale == captured[1].lora_scale == 0.4
    assert defaults[0].lora_request is None


@pytest.mark.parametrize(
    ("adapter", "message"),
    [
        ({"name": "missing-path"}, "both name and path"),
        ({"name": "edit", "path": "/tmp/edit", "scale": {}}, "scale"),
        ({"name": "edit", "path": "/tmp/edit", "int_id": []}, "int_id"),
        ({"name": "edit", "path": "/tmp/edit", "int_id": True}, "int_id"),
        ({"name": "edit", "path": "/tmp/edit", "int_id": 0}, "int_id"),
        ({"name": "edit", "path": "/tmp/edit", "scale": "inf"}, "scale"),
        ({"name": "edit", "path": "/tmp/edit", "scale": False}, "scale"),
    ],
)
def test_diffusion_chat_invalid_lora_returns_400(mock_engine_client, mocker, adapter, message):
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse

    server = build_serving_chat(engine_client=mock_engine_client)
    server._diffusion_engine = mocker.Mock(stage_configs=[{}, {}])
    server._extract_diffusion_prompt_and_media = mocker.Mock(return_value=("cat", [], [], []))
    invalid_response = asyncio.run(
        server._create_diffusion_chat_completion(
            ChatCompletionRequest(model="test", messages=[]),
            normalized_extra_args={},
            diffusion_request_args={"lora": adapter},
        )
    )
    server._diffusion_engine.generate.assert_not_called()
    assert isinstance(invalid_response, ErrorResponse)
    assert invalid_response.error.code == 400
    assert message in invalid_response.error.message

    with pytest.raises(ValueError, match=message):
        server._prepare_diffusion_image_request(prompt="cat", extra_body={"lora": adapter})
