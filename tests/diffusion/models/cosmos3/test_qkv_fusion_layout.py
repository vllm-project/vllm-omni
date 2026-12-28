# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config, ModelOptMixedPrecisionConfig

from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
from vllm_omni.diffusion.models.cosmos3.qkv_fusion import (
    Cosmos3QKVLayoutResolver,
    parse_qkv_fusion_policy,
    prepare_qkv_scales,
    read_qkv_scales,
)
from vllm_omni.quantization.component_config import ComponentQuantizationConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_GEN = "gen_layers.0.cross_attention"
_UND = "language_model.layers.0.self_attn"


@pytest.mark.parametrize("algo", ["FP8", "NVFP4"])
def test_sharded_qkv_scale_policy(tmp_path, algo):
    if algo == "FP8":
        quant = ModelOptFp8Config("FP8", True, None, [])
    else:
        quant = ModelOptMixedPrecisionConfig.from_config(
            {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "group_size": 16,
                "exclude_modules": [],
                "quantized_layers": {
                    f"{prefix}.to_{part}": {"quant_algo": algo} for prefix in (_GEN, _UND) for part in "qkv"
                },
            }
        )

    # Both pathways have activation and weight scales in different files.
    folder = tmp_path / "transformer"
    folder.mkdir()
    files = []
    for suffix in ("input_scale", "weight_scale" if algo == "FP8" else "weight_scale_2"):
        tensors = {}
        for i, part in enumerate("qkv"):
            gen = f"model.layers.0.self_attn.add_{part}_proj.{suffix}"
            und = f"transformer.language_model.layers.0.self_attn.to_{part}.{suffix}"
            tensors[gen] = torch.tensor(1.0 if suffix == "input_scale" else float(i + 1))
            tensors[und] = torch.tensor(2.0)
        filename = f"{suffix}.safetensors"
        save_file(tensors, folder / filename)
        files.append(str(folder / filename))

    def read_scales():
        return read_qkv_scales(files, Cosmos3OmniDiffusersPipeline.remap_checkpoint_key)

    resolver = Cosmos3QKVLayoutResolver("auto", torch.bfloat16, read_scales)
    assert resolver(_UND, quant) == "packed"
    assert resolver(_GEN, quant) == "split"
    resolver = Cosmos3QKVLayoutResolver("requantize", torch.bfloat16, read_scales)
    assert resolver(_GEN, quant) == "packed"
    assert resolver(_UND, quant) == "packed"
    for invalid in (3.0, 0.0, float("nan"), float("inf")):
        resolver.scales[f"{_GEN}.to_v.input_scale"] = invalid
        assert resolver(_GEN, quant) == "split"
    del resolver.scales[f"{_GEN}.to_v.input_scale"]
    assert resolver(_GEN, quant) == "split"


def _unexpected_read():
    pytest.fail("scale data should be fetched only for compatible quantized projections")


def test_qkv_policy_dense_disabled_and_partial_exclusion():
    resolver = Cosmos3QKVLayoutResolver("off", torch.bfloat16, _unexpected_read)
    assert resolver(_GEN, None) == "split"
    resolver = Cosmos3QKVLayoutResolver("auto", torch.bfloat16, _unexpected_read)
    assert resolver(_GEN, None) == "packed"
    quant = ModelOptFp8Config("FP8", True, None, [f"{_GEN}.to_k"])
    assert resolver(_GEN, quant) == "split"
    # Neither rule matches to_qkv on its own.
    # Together they exclude all three shards, so RC0 keeps the fused projection dense.
    quant = ModelOptFp8Config("FP8", True, None, [f"{_GEN}.to_k", f"{_GEN}.to_[qv]"])
    assert resolver(_GEN, quant) == "packed"
    assert quant.is_layer_excluded(f"{_GEN}.to_qkv")


def test_mixed_unlisted_and_excluded_shards():
    mixed = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "group_size": 16,
            "exclude_modules": [f"{_GEN}.to_k"],
            "quantized_layers": {f"{_UND}.to_q": {"quant_algo": "FP8"}},
        }
    )
    resolver = Cosmos3QKVLayoutResolver("auto", torch.bfloat16, _unexpected_read)
    assert resolver(_GEN, mixed) == "split"


@pytest.mark.parametrize("override", ["to_q", "to_k", "to_qkv"])
def test_component_overrides_require_same_quant_config_instance(override):
    fp8 = ModelOptFp8Config("FP8", True, None, [])
    other_fp8 = ModelOptFp8Config("FP8", True, None, [])
    router = ComponentQuantizationConfig({f"{_GEN}.{override}": other_fp8}, default_config=fp8)
    resolver = Cosmos3QKVLayoutResolver("auto", torch.bfloat16, _unexpected_read)
    assert resolver(_GEN, router) == "split"


def test_component_leaf_shared_by_packed_and_logical_projections():
    fp8 = ModelOptFp8Config("FP8", True, None, [])
    router = ComponentQuantizationConfig({_GEN: fp8, _UND: None})
    scales = {f"{_GEN}.to_{part}.{suffix}": 1.0 for part in "qkv" for suffix in ("input_scale", "weight_scale")}
    resolver = Cosmos3QKVLayoutResolver("auto", torch.bfloat16, lambda: scales)
    assert resolver(_GEN, router) == "packed"
    assert fp8.packed_modules_mapping["to_qkv"] == ["to_q", "to_k", "to_v"]
    assert resolver(_UND, router) == "packed"


def test_parse_qkv_fusion_policy():
    assert parse_qkv_fusion_policy(SimpleNamespace()) == "off"
    assert parse_qkv_fusion_policy(SimpleNamespace(additional_config=None)) == "off"
    for policy in ("off", "auto", "requantize"):
        assert parse_qkv_fusion_policy(SimpleNamespace(additional_config={"cosmos3_qkv_fusion": policy})) == policy
    with pytest.raises(ValueError, match="cosmos3_qkv_fusion"):
        parse_qkv_fusion_policy(SimpleNamespace(additional_config={"cosmos3_qkv_fusion": True}))


@pytest.mark.parametrize(
    "loading",
    [
        {"enable_layerwise_offload": True},
        {"parallel_config": SimpleNamespace(use_hsdp=True), "hsdp_weight_load_strategy": "pre_sharded"},
    ],
    ids=["layerwise-offload", "pre-sharded-hsdp"],
)
def test_invalid_policy_rejected_when_loading_requires_split(loading):
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer

    config = SimpleNamespace(
        tf_model_config={"hidden_size": 8, "num_hidden_layers": 0, "vocab_size": 16},
        dtype=torch.bfloat16,
        additional_config={"cosmos3_qkv_fusion": "always"},
        **loading,
    )
    with pytest.raises(ValueError, match="cosmos3_qkv_fusion"):
        Cosmos3VFMTransformer(config)


@pytest.mark.parametrize("scale", [0.0, 2**-9, 1.0])
def test_nvfp4_rebase_rejects_only_new_zero_blocks(scale):
    layer = torch.nn.Module()
    layer.input_scale = torch.ones(3)
    layer.weight_scale_2 = torch.tensor([1.0, 4.0, 4.0])
    layer.output_partition_sizes = [1, 1, 1]
    layer.weight_scale = torch.tensor([[scale], [1.0], [1.0]], dtype=torch.float8_e4m3fn)
    if scale == 2**-9:
        with pytest.raises(ValueError, match="NVFP4 block scales underflowed"):
            prepare_qkv_scales(layer, _GEN, requantize=True)
    else:
        prepare_qkv_scales(layer, _GEN, requantize=True)
        assert layer.weight_scale.float().flatten().tolist() == [scale / 4, 1.0, 1.0]
        assert layer.weight_scale_2.tolist() == [4.0] * 3
