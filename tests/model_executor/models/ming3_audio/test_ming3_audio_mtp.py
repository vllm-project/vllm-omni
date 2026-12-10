# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib
from pathlib import Path

import pytest
from transformers import LlamaConfig
from vllm.config import ParallelConfig, SpeculativeConfig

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


@pytest.fixture(scope="module")
def ming3_audio_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_path = tmp_path_factory.mktemp("ming3_audio_mtp")
    _ming3_audio_config().save_pretrained(model_path)
    return model_path


def test_override_drafts_from_text_backbone():
    config = _ming3_audio_config()
    config.quantization_config = {"quant_method": "fp8"}

    draft = SpeculativeConfig.hf_config_override(config)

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

    draft = SpeculativeConfig.hf_config_override(config)

    assert draft.quantization_config == {"quant_method": "awq"}


def test_override_passes_transformers_mtp_overrides_to_upstream():
    config = _ming3_audio_config()

    draft = SpeculativeConfig.hf_config_override(config, {"n_predict": 1})

    assert draft is config
    assert draft.architectures == [_ARCH]
    assert draft.n_predict == 1


def test_override_leaves_other_architectures_to_upstream():
    config = LlamaConfig(architectures=["LlamaForCausalLM"])

    assert SpeculativeConfig.hf_config_override(config) is config
    assert config.architectures == ["LlamaForCausalLM"]


def test_mtp_speculative_config_resolves_drafter(ming3_audio_path: Path):
    target = OmniModelConfig(
        model=str(ming3_audio_path),
        skip_tokenizer_init=True,
        max_model_len=128,
        model_arch=_ARCH,
        model_stage="thinker",
        hf_config_name="text_config",
    )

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
    override = draft.hf_overrides.func
    assert override is mtp.hf_config_override
    assert getattr(importlib.import_module(override.__module__), override.__qualname__) is override


def test_patch_is_installed():
    assert SpeculativeConfig.hf_config_override is mtp.hf_config_override
