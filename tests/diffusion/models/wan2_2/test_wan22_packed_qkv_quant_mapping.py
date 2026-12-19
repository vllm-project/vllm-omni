# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests: WanTransformer3DModel binds its packed QKV mapping to the quant config.

The registry calls vLLM's ``configure_quant_config`` with the pipeline class
(Wan22Pipeline / Wan22I2VPipeline / VACE), which declares no
``packed_modules_mapping``. Without the transformer binding its own mapping,
``ignored_layers`` naming ``to_q``/``to_k``/``to_v`` did not cover the fused
``to_qkv``, which was then quantized anyway.

All tests are pure-CPU and use only synthetic weights.
"""

import pytest
import torch
from torch.nn import functional as F
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.utils.network_utils import get_file_store_init_method
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.models.wan2_2 import wan2_2_transformer as wan
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformer3DModel
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.factory import resolve_quant_config_from_disk

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _QuantizedMarker(UnquantizedLinearMethod):
    """Stands in for a real quantized method so linears still build on CPU."""


class _SkipPolicyQuantConfig(QuantizationConfig):
    """Applies vLLM's real ignored_layers policy, as DiffusionMXFP8Config does."""

    def __init__(self, ignored_layers: list[str]) -> None:
        super().__init__()
        self.ignored_layers = ignored_layers

    def get_name(self) -> str:
        return "skip_policy"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_SkipPolicyQuantConfig":
        return cls([])

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if isinstance(layer, LinearBase):
            if is_layer_skipped(prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping):
                return UnquantizedLinearMethod()
            return _QuantizedMarker()
        return None


@pytest.fixture
def tp1_group(monkeypatch):
    """Single-process vllm-omni parallel groups (TP/PP/SP = 1) so the model constructs on CPU."""
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.platforms import current_omni_platform
    from vllm_omni.platforms.interface import UnspecifiedOmniPlatform

    if isinstance(current_omni_platform, UnspecifiedOmniPlatform):
        monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: 1)
        monkeypatch.setattr(current_omni_platform, "set_device", lambda device: None)
        monkeypatch.setattr(
            current_omni_platform,
            "resolve_diffusion_attn_backend",
            lambda **kwargs: "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend",
        )
        # Keep this CPU-only override out of the process-wide backend cache.
        monkeypatch.setattr(selector, "_cached_get_backend_cls", selector._cached_get_backend_cls.__wrapped__)

    # A fresh file store avoids the free-port probe/bind race of env://.
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=get_file_store_init_method(),
        backend="gloo",
    )
    try:
        initialize_model_parallel(backend="gloo")
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_env()


# T2V (no image branch) and I2V (added K/V projections for the image tokens).
_VARIANTS = {
    "t2v": {},
    "i2v": {"image_dim": 16, "added_kv_proj_dim": 16},
}


def _tiny_wan_transformer(quant_config: QuantizationConfig | None, variant: str) -> WanTransformer3DModel:
    return WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        text_dim=16,
        freq_dim=16,
        ffn_dim=64,
        num_layers=2,
        quant_config=quant_config,
        **_VARIANTS[variant],
    )


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_wan_binds_packed_qkv_mapping_to_quant_config(tp1_group, variant):
    quant_config = _SkipPolicyQuantConfig(ignored_layers=[])
    assert quant_config.packed_modules_mapping == {}

    _tiny_wan_transformer(quant_config, variant)

    assert quant_config.packed_modules_mapping == WanTransformer3DModel.packed_modules_mapping


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_wan_ignored_qkv_shards_skip_fused_to_qkv(tp1_group, variant):
    ignored = [f"blocks.0.attn1.{name}" for name in ("to_q", "to_k", "to_v")]
    model = _tiny_wan_transformer(_SkipPolicyQuantConfig(ignored_layers=ignored), variant)

    methods = {
        name: type(module.quant_method) for name, module in model.named_modules() if isinstance(module, LinearBase)
    }
    assert methods["blocks.0.attn1.to_qkv"] is UnquantizedLinearMethod
    # Only the ignored layer is skipped: the other block and linears stay quantized.
    assert methods["blocks.1.attn1.to_qkv"] is _QuantizedMarker
    assert methods["blocks.0.attn1.to_out"] is _QuantizedMarker
    assert methods["blocks.0.attn2.to_q"] is _QuantizedMarker


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_wan_partially_ignored_qkv_shards_are_rejected(tp1_group, variant):
    """Mixed precision inside the fused to_qkv cannot be honored and must fail loudly."""
    with pytest.raises(ValueError, match="some but not all shards"):
        _tiny_wan_transformer(_SkipPolicyQuantConfig(ignored_layers=["blocks.0.attn1.to_q"]), variant)


@pytest.fixture
def cpu_projection_calls(monkeypatch):
    """Exercise real method selection and TP loaders, substituting CPU GEMMs only."""
    calls = []

    def init(self):
        self.use_marlin = False
        self.requantization_source = None

    def apply(self, layer, x, bias=None):
        calls.append((layer, x))
        return F.linear(x, layer.weight, bias)

    fp8 = Fp8PerTensorOnlineLinearMethod
    monkeypatch.setattr(fp8, "__init__", init)
    monkeypatch.setattr(fp8, "create_weights", UnquantizedLinearMethod.create_weights)
    monkeypatch.setattr(fp8, "apply", apply)
    monkeypatch.setattr(UnquantizedLinearMethod, "apply", apply)
    with set_default_torch_dtype(torch.bfloat16):
        yield calls


@pytest.mark.parametrize("size, rank", [(1, 0), (2, 0), (2, 1)])
def test_wan_fp8_qk_bf16_v_projections(tp1_group, cpu_projection_calls, monkeypatch, size, rank):
    # Simulate each TP rank independently, without collectives.
    for module in (wan, linear):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: size)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
    config = build_quant_config({"method": "fp8", "wan_bf16_v_blocks": [1]})
    model = _tiny_wan_transformer(config, "t2v")
    assert isinstance(model.blocks[0].attn1.to_qkv, linear.QKVParallelLinear)
    assert isinstance(model.blocks[1].attn2.to_v.quant_method, Fp8PerTensorOnlineLinearMethod)
    attn = model.blocks[1].attn1
    assert not hasattr(attn, "to_qkv")
    assert isinstance(attn.to_qk.quant_method, Fp8PerTensorOnlineLinearMethod)
    assert isinstance(attn.to_v.quant_method, UnquantizedLinearMethod)
    assert attn.num_heads == attn.num_kv_heads == 2 // size

    gen = torch.Generator().manual_seed(11516)
    prefix = "blocks.1.attn1."
    weights = {
        f"{prefix}to_{proj}.{name}": torch.randn(shape, generator=gen)
        for proj in "kvq"
        for name, shape in (("bias", (32,)), ("weight", (32, 32)))
    }
    loaded = model.load_weights(weights.items())
    assert set(weights) | {prefix + "to_qk.weight", prefix + "to_qk.bias"} <= loaded
    x = torch.randn(2, 3, 32, generator=gen)
    actual = attn._project_qkv(x)
    assert [layer for layer, _ in cpu_projection_calls] == [attn.to_qk, attn.to_v]
    assert all(inputs is x for _, inputs in cpu_projection_calls)
    for proj, output in zip("qkv", actual, strict=True):
        weight, bias = (weights[f"{prefix}to_{proj}.{name}"].chunk(size)[rank] for name in ("weight", "bias"))
        torch.testing.assert_close(output, F.linear(x, weight, bias))
    with pytest.raises(ValueError, match="BF16 hidden states"):
        attn._project_qkv(x.half())


def test_wan_bf16_v_policy(tp1_group, cpu_projection_calls):
    for selected, expected in [("all", True), ([], False)]:
        config = build_quant_config("fp8", wan_bf16_v_blocks=selected)
        model = _tiny_wan_transformer(config, "t2v")
        assert all(hasattr(block.attn1, "to_v") == expected for block in model.blocks)

    with pytest.raises(ValueError, match="num_layers"):
        _tiny_wan_transformer(build_quant_config("fp8", wan_bf16_v_blocks=[2]), "t2v")
    with pytest.raises(ValueError, match="ignored_layers"):
        config = build_quant_config("fp8", wan_bf16_v_blocks=[0], ignored_layers=["blocks.0.attn1.to_qkv"])
        _tiny_wan_transformer(config, "t2v")


@pytest.mark.parametrize("invalid", [[-1], [False], [1.0], "0", 1])
def test_wan_bf16_v_invalid_indices(invalid):
    with pytest.raises(ValueError, match="wan_bf16_v_blocks"):
        build_quant_config("fp8", wan_bf16_v_blocks=invalid)


def test_wan_bf16_v_requires_online_checkpoint():
    config = build_quant_config("fp8", wan_bf16_v_blocks=[0])
    from_disk = resolve_quant_config_from_disk(config, {"quant_method": "fp8", "ignored_layers": ["proj"]})
    assert from_disk.wan_bf16_v_blocks == [0]
    offline = {"quant_method": "fp8", "is_checkpoint_fp8_serialized": True}
    with pytest.raises(ValueError, match="BF16 checkpoint"):
        resolve_quant_config_from_disk(config, offline)
    with pytest.raises(ValueError, match="BF16 checkpoint"):
        build_quant_config(offline | {"wan_bf16_v_blocks": [0]})
