# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""L1 CPU unit tests for Breeze-TTS-2 Ascend NPU enablement."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig, LlamaConfig, T5Gemma2TextConfig
from transformers.models.t5gemma2.modeling_t5gemma2 import T5Gemma2EncoderLayer, T5Gemma2TextEncoder
from vllm.config import CompilationMode, LoadConfig
from vllm.platforms import current_platform
from vllm.transformers_utils.config import _CONFIG_REGISTRY

import vllm_omni
import vllm_omni.transformers_utils.configs as omni_configs
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
from vllm_omni.model_executor.models.breeze_tts_2.compile_utils import (
    breeze_compile_disabled_reason,
    maybe_compile_breeze,
)
from vllm_omni.model_executor.models.breeze_tts_2.configuration_breeze import BreezeConfig
from vllm_omni.model_executor.models.breeze_tts_2.depth_decoder import (
    BreezeDepthDecoder,
    BreezeDepthLayer,
    sample_graph_logits,
)
from vllm_omni.model_executor.models.breeze_tts_2.pipeline import BREEZE_TTS_2_PIPELINE
from vllm_omni.model_executor.models.breeze_tts_2.reference_encoder import BreezeReferenceEncoder
from vllm_omni.model_executor.models.breeze_tts_2.text_encoder_graph import BreezeTextEncoderCompiled
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Config,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_tiny_text_encoder() -> tuple[T5Gemma2TextEncoder, torch.nn.Linear]:
    config = T5Gemma2TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=16,
        layer_types=["full_attention"],
        dropout_rate=0.0,
    )
    config._attn_implementation = "sdpa"
    encoder = T5Gemma2TextEncoder(config).eval()
    projection = torch.nn.Linear(32, 48, bias=False).eval()
    return encoder, projection


def _make_tiny_depth_config() -> LlamaConfig:
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=35,
        max_position_embeddings=16,
        rope_theta=500000.0,
        rope_scaling={
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 0.001953125,
            "high_freq_factor": 0.0078125,
            "original_max_position_embeddings": 16,
        },
    )
    config.num_codebooks = 4
    config.audio_embed_size = 48
    return config


@pytest.mark.parametrize(
    ("inductor_behavior", "device_name"),
    [
        (False, "npu"),
        (NotImplementedError, None),
    ],
    ids=["npu-no-inductor", "unspecified-platform"],
)
def test_maybe_compile_breeze_falls_back_to_eager_on_unsupported_platform(
    monkeypatch: pytest.MonkeyPatch,
    inductor_behavior: bool | type[NotImplementedError],
    device_name: str | None,
) -> None:
    if inductor_behavior is NotImplementedError:

        def _raise_not_impl() -> bool:
            raise NotImplementedError

        monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", _raise_not_impl)
    else:
        monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: bool(inductor_behavior))
    monkeypatch.setattr(current_omni_platform, "device_name", device_name, raising=False)
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.compile must not be called")),
    )

    def _dummy(x: torch.Tensor) -> torch.Tensor:
        return x

    reason = breeze_compile_disabled_reason()
    assert reason is not None
    assert "does not support torch.compile inductor" in reason
    assert maybe_compile_breeze(_dummy, component="depth_decoder.layer") is _dummy


def test_maybe_compile_breeze_respects_enforce_eager_and_compilation_mode_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: True)
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.compile must not be called")),
    )

    def _dummy(x: torch.Tensor) -> torch.Tensor:
        return x

    assert maybe_compile_breeze(_dummy, component="text_encoder", enforce_eager=True) is _dummy

    eager_cfg = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))
    assert maybe_compile_breeze(_dummy, component="reference_encoder", vllm_config=eager_cfg) is _dummy

    none_mode_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    assert maybe_compile_breeze(_dummy, component="depth_decoder.layer", vllm_config=none_mode_cfg) is _dummy


def test_maybe_compile_breeze_delegates_to_torch_compile_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: True)
    recorded: list[tuple[object, dict[str, object]]] = []

    def _sentinel(x: torch.Tensor) -> torch.Tensor:
        return x

    def _fake_compile(fn: object, **kwargs: object) -> object:
        recorded.append((fn, kwargs))
        return _sentinel

    monkeypatch.setattr(torch, "compile", _fake_compile)

    def _dummy(x: torch.Tensor) -> torch.Tensor:
        return x

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE),
    )
    compiled = maybe_compile_breeze(
        _dummy,
        component="text_encoder",
        vllm_config=vllm_cfg,
        fullgraph=True,
        dynamic=True,
        options={"epilogue_fusion": False},
    )
    assert compiled is _sentinel
    assert recorded == [(_dummy, {"fullgraph": True, "dynamic": True, "options": {"epilogue_fusion": False}})]


@torch.inference_mode()
def test_breeze_components_run_eagerly_without_torch_compile_on_non_inductor_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: False)
    monkeypatch.setattr(current_omni_platform, "device_name", "npu", raising=False)
    monkeypatch.setattr(current_omni_platform, "capture_graph", lambda capture, generators=(): None)
    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(
        torch,
        "compile",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.compile must not be called")),
    )

    # 1. Text encoder compiled wrapper falls back to eager and skips Dynamo warmup.
    encoder, projection = _make_tiny_text_encoder()
    text_compiled = BreezeTextEncoderCompiled(encoder, projection, enforce_eager=True)
    assert text_compiled._layer is T5Gemma2EncoderLayer.forward
    text_compiled.warmup(2)
    outputs = text_compiled.run_batch([torch.randint(0, 64, (5,), dtype=torch.long)])
    assert len(outputs) == 1
    assert outputs[0].shape == (5, 48)

    # 2. Depth decoder uses eager layer + eager sampler and skips graph capture.
    depth = BreezeDepthDecoder(_make_tiny_depth_config(), enforce_eager=True).eval()
    torch.nn.init.normal_(depth.codebooks_head, std=0.1)
    hidden = torch.randn(1, 48)
    first = torch.tensor([3], dtype=torch.long)
    frames = depth.generate_frames(
        hidden,
        first,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        generators=[torch.Generator().manual_seed(42)],
    )
    assert depth._compiled_layer is BreezeDepthLayer.forward
    assert depth._compiled_sampler is sample_graph_logits
    assert depth._graphs[(1, 1, True)].graph is None
    assert frames.shape == (1, 4)

    # 3. Reference encoder falls back to eager _encode_impl.
    codec_cfg = Qwen3TTSTokenizerV2Config(
        encoder_config=dict(
            hidden_size=16,
            num_filters=4,
            upsampling_ratios=[8, 6, 5, 4],
            num_residual_layers=1,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=32,
            codebook_size=32,
            codebook_dim=8,
            vector_quantization_hidden_dimension=8,
            num_quantizers=4,
            upsample_groups=16,
        ),
        encoder_valid_num_quantizers=3,
    )
    monkeypatch.setattr(Qwen3TTSTokenizerV2Config, "from_pretrained", lambda *a, **kw: codec_cfg)
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="unused", revision=None, enforce_eager=True),
        load_config=LoadConfig(),
    )
    ref_encoder = BreezeReferenceEncoder(vllm_cfg)
    assert ref_encoder._compiled_encode == ref_encoder._encode_impl


def test_breeze_config_auto_registered_on_vllm_omni_import(tmp_path: Path) -> None:
    assert vllm_omni is not None
    assert omni_configs.BreezeConfig is BreezeConfig
    assert isinstance(AutoConfig.for_model("breeze"), BreezeConfig)
    assert _CONFIG_REGISTRY.get("breeze") is BreezeConfig

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "model_type": "breeze",
                "architectures": ["BreezeForConditionalGeneration"],
            }
        ),
        encoding="utf-8",
    )
    loaded = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, BreezeConfig)
    assert loaded.model_type == "breeze"


@pytest.mark.parametrize("profile", ["breeze_tts_2.yaml", "breeze_tts.yaml"])
def test_breeze_deploy_profiles_npu_override_enables_eager_and_clears_cuda_graphs(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "npu", raising=False)

    deploy_path = get_deploy_config_path(profile)
    deploy = load_deploy_config(deploy_path)
    stages = merge_pipeline_deploy(BREEZE_TTS_2_PIPELINE, deploy)

    assert len(stages) == 2
    stage0 = stages[0].yaml_engine_args
    stage1 = stages[1].yaml_engine_args

    assert stage0["enforce_eager"] is True
    assert "compilation_config" not in stage0
    assert stage0["max_num_seqs"] == 2
    assert stage0["enable_prefix_caching"] is False
    assert stage0["enable_chunked_prefill"] is False
    assert stage0["async_scheduling"] is False
    assert stage0["kv_cache_memory_bytes"] == 536870912

    assert stage1["enforce_eager"] is True
    assert stage1["max_num_seqs"] == 2

    assert deploy.connectors is not None
    shm_extra = deploy.connectors["shm"]["extra"]
    assert shm_extra["decode_cudagraph_batch_sizes"] == []
    assert shm_extra["codec_streaming"] is True
    assert shm_extra["codec_chunk_ramp"] == [1, 2, 4, 5]

    transfer_cfg = load_omni_transfer_config(deploy_path)
    assert transfer_cfg is not None
    assert transfer_cfg.connectors[("0", "1")].extra["decode_cudagraph_batch_sizes"] == []


@pytest.mark.parametrize("profile", ["breeze_tts_2.yaml", "breeze_tts.yaml"])
def test_breeze_deploy_profiles_preserve_cuda_defaults(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
) -> None:
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda", raising=False)

    deploy_path = get_deploy_config_path(profile)
    deploy = load_deploy_config(deploy_path)
    stages = merge_pipeline_deploy(BREEZE_TTS_2_PIPELINE, deploy)

    stage0 = stages[0].yaml_engine_args
    stage1 = stages[1].yaml_engine_args

    assert stage0["enforce_eager"] is False
    assert stage0["compilation_config"] == {
        "mode": 3,
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": [1, 2, 32, 64, 128, 256],
    }
    assert stage1["enforce_eager"] is False

    assert deploy.connectors is not None
    assert deploy.connectors["shm"]["extra"]["decode_cudagraph_batch_sizes"] == [1, 2]

    transfer_cfg = load_omni_transfer_config(deploy_path)
    assert transfer_cfg is not None
    assert transfer_cfg.connectors[("0", "1")].extra["decode_cudagraph_batch_sizes"] == [1, 2]
