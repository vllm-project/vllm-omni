# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""XPU parity tests for the Base network. No checkpoint required."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.offloader.test_dlo_mmap_cache import _build_backend
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2 import modeling as model
from vllm_omni.diffusion.models.magi2 import pipeline
from vllm_omni.diffusion.models.magi2.configuration import Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.layers.xpu import moe_ops
from vllm_omni.diffusion.models.magi2.weight_loading import load_mxfp8_bank

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, *hardware_marks(res={"xpu": "B60"}, num_cards=1)]


@pytest.fixture(autouse=True)
def _xpu():
    if not torch.xpu.is_available():
        pytest.skip("Requires an XPU")
    torch.manual_seed(42)


def _error(actual, expected):
    return ((actual.float().cpu() - expected.float()).norm() / expected.float().norm()).item()


@pytest.mark.parametrize("keys", [139, 97])
@torch.inference_mode()
def test_attention_block_returns_a_usable_lse(monkeypatch, keys):
    q = torch.randn(139, 64, 128).bfloat16()
    k, v = torch.randn(2, keys, 8, 128).bfloat16()
    expected, expected_lse = model._torch_attention_with_lse(q, k, v)
    monkeypatch.setattr(model, "_torch_attention_with_lse", lambda *args: pytest.fail("unexpected reference path"))
    out, lse = model._attention_block(q.to("xpu"), k.to("xpu"), v.to("xpu"))
    assert lse.shape == (64, 139)
    torch.testing.assert_close(lse.float().cpu(), expected_lse, atol=5e-3, rtol=1e-3)
    assert _error(out, expected) < 0.01


@torch.inference_mode()
def test_attention_applies_sinks_and_zeroes_padding():
    q = torch.randn(139, 64, 128).bfloat16()
    k, v = torch.randn(2, 139, 8, 128).bfloat16()
    sinks = torch.linspace(-5, 9, 64)
    expected = model.attention_with_sinks(q, k, v, sinks, 133)
    actual = model.attention_with_sinks(*(t.to("xpu") for t in (q, k, v, sinks)), 133)
    assert _error(actual, expected) < 0.01
    assert not actual[133:].any()


def _moe(**config):
    """Small routed experts; Xe2 cards have no fused gate/up kernel to run them."""
    import vllm_xpu_kernels.fused_moe_interface  # noqa: F401

    if torch.ops._xpu_C.is_xe2_arch():
        pytest.skip("MAGI-2 experts need the Xe3 fused gate/up kernel")
    settings = dict(num_heads=4, num_experts=8, top_k=2, layers=(0,), expert_intermediate_size=2048)
    moe = model.Magi2MultiHeadMoE(2048, Magi2MoEConfig(**settings, **config))
    return moe


def _fill(moe):
    for weight in (moe.W_gate_up, moe.W_down):
        weight.data = torch.randn(weight.shape).mul_(weight.shape[-1] ** -0.5).bfloat16()
    moe.router.weight.data = torch.randn(moe.router.weight.shape).mul_(moe.d_head**-0.5)
    return moe


@pytest.mark.parametrize("chunk_tokens", [16384, 37])
@torch.inference_mode()
def test_bf16_experts_match_the_reference(monkeypatch, chunk_tokens):
    monkeypatch.setattr(moe_ops, "_CHUNK_TOKENS", chunk_tokens)
    moe = _fill(_moe())
    x = torch.randn(300, 2048).bfloat16()
    expected = moe(x)
    moe.to("xpu")
    for _ in range(2):
        assert _error(moe(x.to("xpu")), expected) < 0.01


@torch.inference_mode()
def test_online_mxfp8_experts_stay_close_to_bf16():
    reference = _fill(_moe())
    x = torch.randn(300, 2048).bfloat16()
    expected = reference(x)
    moe = _moe(online_mxfp8=True).to("xpu")
    moe.router.weight.data = reference.router.weight.data.to("xpu")
    moe.router.expert_bias.zero_()
    for key in model.EXPERT_WEIGHT_NAMES:
        load_mxfp8_bank(getattr(moe, key), getattr(moe, f"{key}_scale"), getattr(reference, key).data)
    for _ in range(2):
        assert _error(moe(x.to("xpu")), expected) < 0.1


def _swapping_pipeline(monkeypatch, layers):
    """A pipeline whose encoder never fits beside the DiT."""
    pipe = pipeline.Magi2VideoPipeline.__new__(pipeline.Magi2VideoPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = SimpleNamespace(block=SimpleNamespace(layers=layers))
    pipe.od_config = SimpleNamespace(pin_cpu_memory=True)
    pipe.device_str, pipe._keep_encoder, pipe._keep_codecs, pipe._hsdp_dp = "xpu:0", False, False, False
    pipe.text_encoder = pipeline._Magi2StagedComponent(torch.nn.Linear(1024, 1024), "xpu:0", pin_memory=True)
    monkeypatch.setattr(
        pipeline, "resolve_offload", lambda config: SimpleNamespace(strategy=pipeline.OffloadStrategy.NONE)
    )
    monkeypatch.setattr(pipeline, "_ENCODER_HEADROOM_BYTES", 0)
    monkeypatch.setattr(pipeline.current_omni_platform, "get_free_memory", lambda device: 0)
    return pipe


def test_encoder_swaps_only_the_layers_it_needs(monkeypatch):
    """The DiT layers leave for the encoder and return unchanged, also when encoding fails."""
    layers = torch.nn.ModuleList(torch.nn.Linear(1024, 1024, bias=False) for _ in range(4)).to("xpu")
    expected = [layer.weight.detach().cpu().clone() for layer in layers]
    pipe = _swapping_pipeline(monkeypatch, layers)
    for fail in (False, True):
        with pytest.raises(RuntimeError, match="stop") if fail else nullcontext():
            with pipe._component_on_device(pipe.text_encoder) as encoder:
                assert encoder.weight.device.type == "xpu"
                assert [layer.weight.device.type for layer in layers] == ["xpu", "xpu", "cpu", "cpu"]
                if fail:
                    raise RuntimeError("stop")
        for layer, weight in zip(layers, expected, strict=True):
            assert layer.weight.device.type == "xpu"
            assert torch.equal(layer.weight.cpu(), weight)


def test_sliced_hyper_connection_matches_one_slice(monkeypatch):
    config = model.Magi2Config(hidden_size=128, head_dim=16, num_heads_q=8)
    mhc = model.Magi2HyperConnection(config, 1).to("xpu")
    torch.manual_seed(0)
    for weight in mhc.parameters():
        torch.nn.init.normal_(weight, std=0.02)
    s = torch.randn(50, config.num_streams, 128, dtype=torch.bfloat16, device="xpu")
    out = torch.randn(50, 128, dtype=torch.bfloat16, device="xpu")
    ctx = SimpleNamespace(sizes=[50])

    def run():
        h_post, h_res, mixed = mhc.pre(s, ctx)
        return mixed, mhc.post(s, out, h_post, h_res)

    expected = [value.cpu() for value in run()]
    monkeypatch.setattr(model, "_XPU_MHC_ROWS", 16)
    for actual, reference in zip(run(), expected, strict=True):
        assert _error(actual, reference) < 1e-3


@torch.inference_mode()
def test_encoder_swap_keeps_mxfp8_experts_in_the_kernel_layout(monkeypatch):
    """The first swap comes before the first forward, and every later request restores its snapshot."""
    reference = _fill(_moe())
    x = torch.randn(300, 2048).bfloat16()
    expected = reference(x)
    moe = _moe(online_mxfp8=True).to("xpu")
    moe.router.weight.data = reference.router.weight.data.to("xpu")
    moe.router.expert_bias.zero_()
    for key in model.EXPERT_WEIGHT_NAMES:
        load_mxfp8_bank(getattr(moe, key), getattr(moe, f"{key}_scale"), getattr(reference, key).data)
    pipe = _swapping_pipeline(monkeypatch, torch.nn.ModuleList([moe]))
    for _ in range(3):
        with pipe._component_on_device(pipe.text_encoder):
            assert moe.W_gate_up.device.type == "cpu"
        assert _error(moe(x.to("xpu")), expected) < 0.1


@pytest.mark.parametrize(("budget", "count"), [(0, 0), (90, 5)])
def test_dlo_mmap_cache_streams_pinned_blocks_to_xpu(tmp_path, budget, count):
    pipeline, backend, expected = _build_backend(tmp_path, budget, 0, torch.device("xpu", 0))
    (hooks,) = backend._all_hook_groups
    cached = [shard for hook in hooks for shard in hook.cpu_shards.values()]
    assert sum(bool(hook.cpu_shards) for hook in hooks) == count
    assert all(shard.is_pinned() for shard in cached)
    for _ in range(3):
        for block, (bank, bias) in zip(pipeline.transformer.blocks, expected, strict=True):
            actual_bank, actual_bias = block()
            assert actual_bank.device.type == "xpu"
            assert torch.equal(actual_bank.cpu(), bank)
            assert torch.equal(actual_bias.cpu(), bias)
    backend.shutdown()
