# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy
import json
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, StrictDataclassError
from pydantic import ValidationError
from transformers import AutoConfig, Qwen3OmniMoeConfig
from vllm.config import DeviceConfig, ModelConfig, VllmConfig
from vllm.config import model as upstream_model

from vllm_omni.config.model import OmniModelConfig, load_outer_hf_config
from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni as model_module
from vllm_omni.model_executor.stage_input_processors import qwen3_omni as processor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PROCESSOR = "vllm_omni.model_executor.stage_input_processors.qwen3_omni"
_FULL = f"{_PROCESSOR}.thinker2talker_full_payload"
_ASYNC = f"{_PROCESSOR}.thinker2talker_async_chunk"
_ACCEPT_LAYER = 7


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    outer = Qwen3OmniMoeConfig(enable_audio_output=True)
    outer.talker_config.accept_hidden_layer = _ACCEPT_LAYER
    model = tmp_path / "weights"
    config_path = tmp_path / "config-repo"
    outer.save_pretrained(model)
    outer.save_pretrained(config_path)

    def resolve_revision(repo, revision, token):
        return "config-revision" if repo == str(config_path) else revision

    monkeypatch.setattr(upstream_model, "resolve_revision", resolve_revision)
    return outer, dict(
        model=str(model),
        hf_config_path=str(config_path),
        revision="weights-revision",
        trust_remote_code=True,
        code_revision="config-code-revision",
        hf_token="test-token",
    )


def _build_model_config(constructor, model_kwargs, producer, selector):
    stage_kwargs = dict(custom_process_next_stage_input_func=producer, hf_config_name=selector)
    if constructor == "direct":
        return OmniModelConfig(**model_kwargs, **stage_kwargs)
    return OmniModelConfig.from_vllm_model_config(ModelConfig(**model_kwargs), **stage_kwargs)


def _cache_miss():
    raise OSError("uncached config") from LocalEntryNotFoundError("uncached config")


@pytest.mark.parametrize("constructor", ["direct", "converted"])
@pytest.mark.parametrize(("producer", "selector"), [(_FULL, "thinker_config"), (_ASYNC, None)])
def test_startup_retains_outer_config_once(checkpoint, monkeypatch, constructor, producer, selector):
    outer, model_kwargs = checkpoint

    def from_pretrained(*args, **kwargs):
        if kwargs.get("local_files_only"):
            _cache_miss()
        return outer

    loader = Mock(side_effect=from_pretrained)
    monkeypatch.setattr(AutoConfig, "from_pretrained", loader)
    config = _build_model_config(constructor, model_kwargs, producer, selector)

    expected = dict(revision="config-revision", trust_remote_code=True, code_revision="config-code-revision")
    assert loader.call_args_list == [
        call(model_kwargs["hf_config_path"], local_files_only=True, token="test-token", **expected),
        call(model_kwargs["hf_config_path"], token="test-token", **expected),
    ]
    assert config.hf_config.model_type == "qwen3_omni_moe_thinker"
    assert config._qwen3_omni_handoff_config is outer
    if selector is not None:
        assert config.hf_text_config is outer.thinker_config.get_text_config()


@pytest.mark.parametrize("name_or_path", ["config-source", None])
def test_outer_loader_falls_back_to_model_revision(checkpoint, monkeypatch, name_or_path):
    outer, _ = checkpoint
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(name_or_path=name_or_path),
        model="model-source",
        revision="sha",
        trust_remote_code=False,
    )
    loader = Mock(return_value=outer)
    monkeypatch.setattr(AutoConfig, "from_pretrained", loader)

    assert load_outer_hf_config(model_config) is outer
    loader.assert_called_once_with(
        name_or_path or model_config.model,
        revision="sha",
        trust_remote_code=False,
        code_revision=None,
        local_files_only=True,
    )


@pytest.mark.parametrize("constructor", ["direct", "converted"])
@pytest.mark.parametrize("missing_field", ["talker_config", "video_token_id"])
def test_startup_rejects_incomplete_outer_config(checkpoint, monkeypatch, constructor, missing_field):
    outer, model_kwargs = checkpoint
    if missing_field == "talker_config":
        outer.talker_config = None
    else:
        outer = SimpleNamespace(
            talker_config=outer.talker_config,
            im_start_token_id=outer.im_start_token_id,
            user_token_id=outer.user_token_id,
            thinker_config=SimpleNamespace(
                audio_token_id=outer.thinker_config.audio_token_id,
                image_token_id=outer.thinker_config.image_token_id,
                get_text_config=outer.thinker_config.get_text_config,
            ),
        )
    monkeypatch.setattr(AutoConfig, "from_pretrained", Mock(return_value=outer))
    with pytest.raises(ValueError, match=rf"Qwen3-Omni Talker handoff config requires {missing_field}"):
        _build_model_config(constructor, model_kwargs, _ASYNC, None)


@pytest.mark.parametrize("constructor", ["direct", "converted"])
@pytest.mark.parametrize("selector", ["thinker_config", None])
@pytest.mark.parametrize("accept_layer", [-1, 8, 9])
def test_startup_rejects_uncapturable_talker_layer(checkpoint, monkeypatch, constructor, selector, accept_layer):
    outer, model_kwargs = checkpoint
    # The restored outer config is the source of the model's capture depth.
    # The unwrapped startup config still has the original, larger depth.
    outer.thinker_config.get_text_config().num_hidden_layers = 8
    outer.talker_config.accept_hidden_layer = accept_layer
    monkeypatch.setattr(AutoConfig, "from_pretrained", Mock(return_value=outer))

    with pytest.raises(ValueError, match=rf"accept_hidden_layer={accept_layer};.*\[0, 8\)"):
        _build_model_config(constructor, model_kwargs, _ASYNC, selector)


@pytest.mark.parametrize("constructor", ["direct", "converted"])
@pytest.mark.parametrize("selector", ["thinker_config", None])
@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("talker", "accept_hidden_layer"),
        ("text", "num_hidden_layers"),
        ("outer", "im_start_token_id"),
        ("outer", "user_token_id"),
        ("thinker", "audio_token_id"),
        ("thinker", "image_token_id"),
        ("thinker", "video_token_id"),
    ],
)
def test_startup_rejects_boolean_handoff_fields(checkpoint, monkeypatch, constructor, selector, section, field, value):
    outer, model_kwargs = checkpoint
    sections = {
        "outer": outer,
        "thinker": outer.thinker_config,
        "talker": outer.talker_config,
        "text": outer.thinker_config.get_text_config(),
    }
    # Exercise Omni's validation of an already-materialized config.
    object.__setattr__(sections[section], field, value)
    monkeypatch.setattr(AutoConfig, "from_pretrained", Mock(return_value=outer))

    with pytest.raises(ValueError, match=rf"Qwen3-Omni Talker handoff config requires .*{field}"):
        _build_model_config(constructor, model_kwargs, _ASYNC, selector)


@pytest.mark.parametrize("constructor", ["direct", "converted"])
def test_startup_chains_malformed_talker_layer_without_online_retry(checkpoint, monkeypatch, constructor):
    _, model_kwargs = checkpoint
    config_path = Path(model_kwargs["hf_config_path"]) / "config.json"
    config = json.loads(config_path.read_text())
    config["talker_config"]["accept_hidden_layer"] = "not-a-layer"
    config_path.write_text(json.dumps(config))
    loader = Mock(wraps=AutoConfig.from_pretrained)
    monkeypatch.setattr(AutoConfig, "from_pretrained", loader)

    with pytest.raises(ValueError, match="Could not load the Qwen3-Omni Talker handoff config") as exc_info:
        _build_model_config(constructor, model_kwargs, _ASYNC, None)

    startup_error = exc_info.value
    if isinstance(startup_error, ValidationError):
        # Direct construction wraps errors from __post_init__ in Pydantic.
        startup_error = startup_error.errors()[0]["ctx"]["error"]
    assert isinstance(startup_error.__cause__, StrictDataclassError)
    assert "accept_hidden_layer" in str(startup_error.__cause__)
    loader.assert_called_once()
    assert loader.call_args.kwargs["local_files_only"] is True


@pytest.fixture
def stage_config(checkpoint, monkeypatch):
    outer, model_kwargs = checkpoint
    loader = Mock(return_value=outer)
    monkeypatch.setattr(AutoConfig, "from_pretrained", loader)
    config = _build_model_config("converted", model_kwargs, _FULL, "thinker_config")
    loader.assert_called_once()
    return config, loader


def test_handoff_config_survives_stage_config_copy_and_spawn_serialization(stage_config):
    model_config, loader = stage_config
    vllm_config = VllmConfig(model_config=model_config, device_config=DeviceConfig(device="cpu"))
    # Use the same pickle round-trip as the stage-core spawn path.
    restored_model = ForkingPickler.loads(ForkingPickler.dumps(model_config))
    restored_vllm = ForkingPickler.loads(ForkingPickler.dumps(vllm_config))
    factors = model_config.compile_factors()
    assert "_qwen3_omni_handoff_config" not in factors
    for config in (copy.copy(model_config), restored_model, restored_vllm.model_config):
        handoff = config._qwen3_omni_handoff_config
        assert handoff.talker_config.accept_hidden_layer == _ACCEPT_LAYER
        assert (
            handoff.thinker_config.video_token_id
            == model_config._qwen3_omni_handoff_config.thinker_config.video_token_id
        )
        assert config.compile_factors() == factors
    loader.assert_called_once()


def test_payload_processors_reuse_startup_config(stage_config):
    model_config, loader = stage_config
    outer = model_config._qwen3_omni_handoff_config
    prompt = [outer.im_start_token_id, outer.user_token_id, outer.thinker_config.audio_token_id]
    request = SimpleNamespace(
        request_id="request",
        external_req_id="request",
        all_token_ids=[*prompt, 3],
        prompt_token_ids=prompt,
        output_token_ids=[3],
        resumable=False,
        additional_information=None,
    )
    manager = SimpleNamespace(
        config=model_config,
        put_req_chunk={"request": 0},
        request_payload={},
    )
    embed = torch.ones(4, 2)
    hidden = torch.full((4, 2), 7.0)
    full = {"hidden_states.layer_0": embed, f"hidden_states.layer_{_ACCEPT_LAYER}": hidden}
    prefill = {"hidden_states": {"layers": {0: embed, _ACCEPT_LAYER: hidden}}}
    decode = {"hidden_states": {"layers": {0: embed[:1], _ACCEPT_LAYER: hidden[:1]}}}

    loader.reset_mock()
    for _ in range(3):
        payload = processor.thinker2talker_full_payload(manager, full, request)
        torch.testing.assert_close(payload["hidden_states"]["output"], hidden)
        manager.put_req_chunk["request"] = 0
        chunk = processor.thinker2talker_async_chunk(manager, prefill, request, is_finished=True)
        assert chunk.meta.prefill_holds_accept_hidden
        expected = embed.clone()
        expected[2] = hidden[2]
        torch.testing.assert_close(chunk.embed.prefill, expected)
        manager.put_req_chunk["request"] = 1
        assert processor.thinker2talker_async_chunk(manager, decode, request, is_finished=True) is not None
    loader.assert_not_called()


@pytest.mark.parametrize("name_or_path", ["dummy", None])
def test_unwrapped_fixture_without_handoff_config_never_loads(monkeypatch, name_or_path):
    loader = Mock()
    monkeypatch.setattr(AutoConfig, "from_pretrained", loader)
    manager = SimpleNamespace(config=SimpleNamespace(hf_config=SimpleNamespace(name_or_path=name_or_path)))
    for _ in range(2):
        with pytest.raises(ValueError, match="Qwen3-Omni Talker handoff config is missing talker_config"):
            processor._get_accept_hidden_layer_index(manager)
    loader.assert_not_called()


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize("config_attr", ["hf_config", "_qwen3_omni_handoff_config"])
def test_payload_lookup_rejects_boolean_talker_layer(value, config_attr):
    config = SimpleNamespace(talker_config=SimpleNamespace(accept_hidden_layer=value))
    manager = SimpleNamespace(config=SimpleNamespace(**{config_attr: config}))
    with pytest.raises(ValueError, match="integer accept_hidden_layer"):
        processor._get_accept_hidden_layer_index(manager)


def test_wrapper_uses_same_config_revision_as_the_payload_processor(stage_config, monkeypatch):
    model_config, loader = stage_config
    outer = model_config._qwen3_omni_handoff_config
    loader.assert_called_once_with(
        model_config.hf_config_path,
        revision="config-revision",
        trust_remote_code=True,
        code_revision="config-code-revision",
        token="test-token",
        local_files_only=True,
    )
    thinker = torch.nn.Module()
    thinker.weight = torch.nn.Parameter(torch.ones(1))
    thinker.language_model = SimpleNamespace(model=SimpleNamespace(start_layer=0))
    thinker.make_empty_intermediate_tensors = Mock()
    monkeypatch.setattr(model_module, "init_vllm_registered_model", lambda **kwargs: thinker)

    device_config = DeviceConfig(device="cpu")
    wrapper = model_module.Qwen3OmniMoeForConditionalGeneration(
        vllm_config=VllmConfig(model_config=model_config, device_config=device_config)
    )
    manager = SimpleNamespace(_get_model_config=lambda: model_config)
    assert wrapper.config is outer
    assert wrapper._thinker_capture_layer_indices() == [0, processor._get_accept_hidden_layer_index(manager)]
    loader.assert_called_once()

    # A plain vLLM model has no retained config. It uses the same loader and options.
    plain = ModelConfig(
        model=model_config.model,
        hf_config_path=model_config.hf_config_path,
        revision=model_config.revision,
        trust_remote_code=model_config.trust_remote_code,
        code_revision=model_config.code_revision,
        hf_token=model_config.hf_token,
    )
    wrapper = model_module.Qwen3OmniMoeForConditionalGeneration(
        vllm_config=VllmConfig(model_config=plain, device_config=device_config)
    )
    assert wrapper.config is outer
    assert not wrapper.is_staged_run
    assert loader.call_count == 2
    assert loader.call_args_list[0] == loader.call_args_list[1]
