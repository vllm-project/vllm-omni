# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as model
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
from vllm_omni.diffusion.models.cosmos3.qkv_fusion import Cosmos3QKVLayoutResolver, NPUPackedQKV

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.usefixtures("_single_rank_tensor_parallel")]
_GEN = "gen_layers.0.cross_attention"


def _resolver(device="A5", policy="auto", eagle=None):
    def no_scales():
        pytest.fail("An online or dense checkpoint should not be scanned for scales")

    return Cosmos3QKVLayoutResolver(policy, torch.bfloat16, no_scales, npu_device=device, eagle=eagle)


@pytest.mark.cpu
@pytest.mark.parametrize("device", ["A2", "A3", "A5"])
def test_npu_layout_preserves_original_names(device):
    from vllm_omni.quantization.int8_config import DiffusionInt8Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    op = nn.Identity()
    choose = _resolver(device, eagle=op)
    cfg = DiffusionInt8Config()
    assert _resolver(device, "off")(_GEN, cfg) == "split"
    assert _resolver(None)(_GEN, cfg) == "split"
    assert _resolver(None)(_GEN, None) == "packed"
    assert choose(_GEN, None) == NPUPackedQKV(None, op)
    original = dict(cfg.packed_modules_mapping or {})
    plan = choose("transformer." + _GEN, cfg)
    assert isinstance(plan, NPUPackedQKV) and plan.eagle is op
    assert plan.config is not cfg
    assert plan.config.packed_modules_mapping["to_qkv"] == ["to_q", "to_k", "to_v"]
    assert (cfg.packed_modules_mapping or {}) == original
    cfg.ignored_layers = [_GEN + ".to_q"]
    assert choose(_GEN, cfg) == "split"
    cfg.ignored_layers = [_GEN + ".to_qkv"]
    assert choose(_GEN, cfg) == "split"
    cfg.ignored_layers = [f"{_GEN}.to_{part}" for part in "qkv"]
    assert choose(_GEN, cfg) == NPUPackedQKV(None, op)
    assert choose(_GEN, DiffusionInt8Config(is_checkpoint_int8_serialized=True)) == "split"
    mx = DiffusionMXFP8Config()
    assert isinstance(choose(_GEN, mx), NPUPackedQKV) == (device == "A5")
    mx.is_checkpoint_mxfp8_serialized = True
    assert choose(_GEN, mx) == "split"


@pytest.mark.cpu
def test_eagle_miss_reuses_projection_and_releases_cache(monkeypatch):
    monkeypatch.setattr(model, "build_attention", lambda **kwargs: nn.Identity())
    calls = []

    def miss(*args):
        calls.append("eagle")

    def launch_error(*args):
        raise RuntimeError("device launch failed")

    attn = model.Cosmos3CausalAttention(
        hidden_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        rms_norm_eps=1e-6,
        qkv_layout=_resolver(eagle=miss)("language_model.layers.0.self_attn", None),
    )
    packed = torch.arange(32.0).reshape(1, 2, 16)

    def project(tensor):
        assert tensor is x
        calls.append("projection")
        return packed

    for layer in (attn.norm_q, attn.norm_k, attn.rotary_embedding):
        monkeypatch.setattr(layer, "forward", layer.forward_native)
    monkeypatch.setattr(attn.to_qkv, "forward", project)
    attn.norm_q.weight.data.fill_(1)
    attn.norm_k.weight.data.fill_(1)
    x = torch.zeros(1, 2, 8)
    cos = torch.ones(1, 2, 1, 2)
    sin = torch.zeros_like(cos)
    q, k, v = attn._project_with_rope(x, cos, sin, qk_norm=True, cache_v=True)
    assert calls == ["projection", "eagle"]
    torch.testing.assert_close(q, attn.norm_q(packed[..., :8].reshape(1, 2, 4, 2)))
    torch.testing.assert_close(k, attn.norm_k(packed[..., 8:12].reshape(1, 2, 2, 2)))
    torch.testing.assert_close(v, packed[..., 12:].reshape(1, 2, 2, 2))
    assert v.untyped_storage().data_ptr() != packed.untyped_storage().data_ptr()
    attn.eagle_op = launch_error
    attn._project_with_rope(x, cos, sin, qk_norm=False)
    assert calls == ["projection", "eagle", "projection"]
    with pytest.raises(RuntimeError, match="device launch failed"):
        attn._project_with_rope(x, cos, sin, qk_norm=True)


def _build_transformer(policy, config=None, **options):
    od_config = SimpleNamespace(
        dtype=torch.bfloat16,
        tf_model_config={"num_hidden_layers": 1, "vocab_size": 16, "intermediate_size": 256},
        additional_config={"cosmos3_qkv_fusion": policy},
        quantization_config=config,
        **options,
    )
    return model.Cosmos3VFMTransformer(od_config)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize("lora_path", [None, "adapter"])
def test_qkv_requantize_dispatch(monkeypatch, lora_path):
    monkeypatch.setattr(model, "build_attention", lambda **kwargs: nn.Identity())
    with torch.device("meta"):
        net = _build_transformer("requantize", lora_path=lora_path)
    for attn in (net.language_model.layers[0].self_attn, net.gen_layers[0].cross_attention):
        assert attn.qkv_layout == "packed"
        assert (attn.eagle_op is not None) == (lora_path is None)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize("tokens", [28, 1024, 6440], ids=["und", "t2i", "t2v25"])
@pytest.mark.parametrize("recipe", ["bf16", "int8", "mxfp8"])
@torch.no_grad()
def test_pipeline_to_eagle(monkeypatch, tokens, recipe):
    from vllm_omni.quantization.int8_config import DiffusionInt8Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    monkeypatch.setattr(model, "build_attention", lambda **kwargs: nn.Identity())
    config = {"bf16": lambda: None, "int8": DiffusionInt8Config, "mxfp8": DiffusionMXFP8Config}[recipe]()
    und = tokens == 28
    prefix = "language_model.layers.0.self_attn" if und else _GEN

    def attention(policy):
        net = _build_transformer(policy, config)
        return net.language_model.layers[0].self_attn if und else net.gen_layers[0].cross_attention

    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("npu"):
            split = attention("off")
            candidate = attention("auto")
    finally:
        torch.set_default_dtype(before)

    assert split.qkv_layout == "split" and split.eagle_op is None
    assert candidate.qkv_layout == "packed"
    op = candidate.eagle_op
    assert op is not None, "Requires the full-width MindIE-SD Eagle wrapper"
    hits = []

    def capture(*args):
        result = op(*args)
        hits.append(result is not None)
        return result

    monkeypatch.setattr(candidate, "eagle_op", capture)
    pipeline = Cosmos3OmniDiffusersPipeline.__new__(Cosmos3OmniDiffusersPipeline)
    nn.Module.__init__(pipeline)
    root = pipeline.transformer = nn.Module()
    root.post_load_weights = lambda: None
    root.validate_loaded_weights = lambda loaded: None
    block = nn.Module()
    if und:
        root.language_model = nn.Module()
        root.language_model.layers = nn.ModuleList([block])
        block.self_attn = candidate
    else:
        root.gen_layers = nn.ModuleList([block])
        block.cross_attention = candidate
    rng = torch.Generator().manual_seed(43)
    linear = candidate.to_qkv

    def checkpoint():
        for part, width in (("v", 1024), ("q", 4096), ("k", 1024)):
            weight = (torch.randn(width, 4096, generator=rng) / 64).bfloat16()
            target = getattr(split, f"to_{part}").weight
            target.weight_loader(target, weight)
            source = f"to_{part}" if und else f"add_{part}_proj"
            yield f"layers.0.self_attn.{source}.weight", weight
            if part != "k":
                assert not hasattr(linear, "weight_scale")

    assert pipeline.load_weights(checkpoint()) == {f"transformer.{prefix}.to_qkv.weight"}
    if recipe != "bf16":
        assert linear.weight.element_size() == 1 and linear.weight_scale.numel() > 0
        expected = "NPUInt8OnlineLinearMethod" if recipe == "int8" else "NPUMxfp8OnlineLinearMethod"
        assert type(linear.quant_method).__name__ == expected
    for attr in ("norm_q", "norm_k"):
        weight = getattr(split, attr).weight
        weight.copy_(torch.randn(128, generator=rng))
        getattr(candidate, attr).weight.copy_(weight)
    x = torch.randn(1, tokens, 4096, generator=rng).to(device="npu", dtype=torch.bfloat16)
    theta = torch.randn(1, tokens, 1, 64, generator=rng).repeat(1, 1, 1, 2)
    cos, sin = theta.cos().to(x), theta.sin().to(x)
    reference = split._project_with_rope(x, cos, sin, qk_norm=True, cache_v=und)
    actual = candidate._project_with_rope(x, cos, sin, qk_norm=True, cache_v=und)
    assert hits == [True]
    for got, want, heads in zip(actual, reference, (32, 8, 8), strict=True):
        assert got.shape == (1, tokens, heads, 128) and got.dtype == torch.bfloat16
        torch.testing.assert_close(got, want, rtol=0.02, atol=0.03125)
