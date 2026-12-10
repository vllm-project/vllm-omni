# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import functools
import importlib
from pathlib import Path

import pytest
from transformers import LlamaConfig
from vllm.config import ParallelConfig, SpeculativeConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

import vllm_omni  # noqa: F401
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.ming3_audio import mtp
from vllm_omni.transformers_utils.configs.ming3_audio import (
    BailingMoeV3AudioConfig,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_ARCH = "BailingMoeV3AudioForConditionalGeneration"


def _ming3_audio_config() -> BailingMoeV3AudioConfig:
    return BailingMoeV3AudioConfig(
        architectures=[_ARCH],
        text_config={
            "model_type": "",
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_nextn_predict_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "vocab_size": 32,
            "max_position_embeddings": 512,
            "head_dim": 16,
            "qk_nope_head_dim": 8,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "kv_lora_rank": 16,
            "q_lora_rank": 16,
        },
        audio_config={"n_mels": 80, "n_audio_state": 8, "n_audio_head": 2, "n_audio_layer": 1},
    )


_mtp_override = functools.partial(mtp.apply_in_mtp_scope, SpeculativeConfig.hf_config_override)


@pytest.fixture(scope="module")
def ming3_audio_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_path = tmp_path_factory.mktemp("ming3_audio_mtp")
    _ming3_audio_config().save_pretrained(model_path)
    return model_path


def test_override_drafts_from_text_backbone():
    config = _ming3_audio_config()
    config.quantization_config = {"quant_method": "fp8"}

    draft = _mtp_override(config)

    assert draft.model_type == "bailing_hybrid_v3_mtp"
    assert draft.architectures == ["BailingMoeV3MTPModel"]
    assert draft.n_predict == 1
    assert draft.num_hidden_layers == 2
    assert draft.quantization_config == {"quant_method": "fp8"}
    assert config.architectures == [_ARCH]
    assert config.text_config.model_type == "bailing_hybrid"


def test_override_keeps_text_backbone_quantization():
    config = _ming3_audio_config()
    config.quantization_config = {"quant_method": "fp8"}
    config.text_config.quantization_config = {"quant_method": "awq"}

    draft = _mtp_override(config)

    assert draft.quantization_config == {"quant_method": "awq"}


def test_override_passes_transformers_mtp_overrides_to_upstream():
    config = _ming3_audio_config()

    draft = mtp.apply_in_mtp_scope(
        functools.partial(SpeculativeConfig.hf_config_override, transformers_mtp_overrides={"n_predict": 1}),
        config,
    )

    assert draft is config
    assert draft.architectures == [_ARCH]
    assert draft.n_predict == 1


def test_override_leaves_other_architectures_to_upstream():
    config = LlamaConfig(architectures=["LlamaForCausalLM"])

    assert _mtp_override(config) is config
    assert config.architectures == ["LlamaForCausalLM"]


def test_override_outside_mtp_keeps_composite_config():
    config = _ming3_audio_config()

    assert SpeculativeConfig.hf_config_override(config) is config
    assert config.architectures == [_ARCH]


def _record_draft_architecture(config):
    config.ming3_test_seen_architectures = list(config.architectures or ())
    return config


_ROPE = {"rope_type": "default", "rope_theta": 12345.0}


def _target_config(model_path: Path, hf_overrides=None) -> OmniModelConfig:
    return OmniModelConfig(
        model=str(model_path),
        hf_overrides=hf_overrides or {},
        skip_tokenizer_init=True,
        max_model_len=128,
        model_arch=_ARCH,
        model_stage="thinker",
        hf_config_name="text_config",
    )


@pytest.mark.parametrize(
    "target_hf_overrides",
    [None, {"text_config": {"rope_parameters": _ROPE}}, _record_draft_architecture],
    ids=["default", "dict", "callable"],
)
def test_mtp_speculative_config_resolves_drafter(ming3_audio_path: Path, target_hf_overrides):
    target = _target_config(ming3_audio_path, target_hf_overrides)

    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )

    draft = spec.draft_model_config
    assert spec.method == "mtp"
    assert draft.architectures == ["BailingMoeV3MTPModel"]
    assert draft.hf_config.model_type == "bailing_hybrid_v3_mtp"
    assert draft.dtype == target.dtype
    if isinstance(target_hf_overrides, dict):
        assert draft.hf_config.rope_parameters["rope_theta"] == _ROPE["rope_theta"]
    if callable(target_hf_overrides):
        assert draft.hf_config.ming3_test_seen_architectures == ["BailingMoeV3MTPModel"]
    assert draft.hf_overrides.func is mtp.apply_in_mtp_scope
    if target_hf_overrides is None:
        override = draft.hf_overrides.args[0].func
        assert override is mtp.hf_config_override
        for func in (mtp.apply_in_mtp_scope, override):
            assert getattr(importlib.import_module(func.__module__), func.__qualname__) is func


def test_draft_model_speculative_config_keeps_composite_architecture(ming3_audio_path: Path):
    with pytest.raises(ValueError, match=_ARCH):
        SpeculativeConfig(
            method="draft_model",
            model=str(ming3_audio_path),
            num_speculative_tokens=1,
            target_model_config=_target_config(ming3_audio_path),
            target_parallel_config=ParallelConfig(),
        )


def test_patch_is_installed():
    assert SpeculativeConfig.hf_config_override is mtp.hf_config_override
    assert MTPSpeculatorConfig.draft_hf_overrides.__func__ is mtp.mtp_draft_hf_overrides
