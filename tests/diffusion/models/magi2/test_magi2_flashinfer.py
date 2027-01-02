# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.magi2 import modeling as model
from vllm_omni.diffusion.models.magi2 import weight_loading
from vllm_omni.diffusion.models.magi2.layers.cuda import flashinfer_moe
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _bank():
    config = model.Magi2MoEConfig(num_experts=4, top_k=2, expert_intermediate_size=16)
    group = Magi2ParallelGroup(None, 8, 3)
    return model.Magi2MultiHeadMoE(64, config, ep_group=group).eval().requires_grad_(False)


def test_native_does_not_need_flashinfer(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.multi_head_latent_moe", None)
    bank = _bank()
    x = torch.rand(3, 2, 4, dtype=torch.bfloat16)
    monkeypatch.setattr(bank, "_route", lambda x: (1, 2))
    monkeypatch.setattr(bank, "_experts", lambda x, probs, ids: x + probs + ids)
    assert torch.equal(bank._local_experts(x), x + 1 + 2)
    with pytest.raises(ImportError, match="multi_head_latent_moe"):
        weight_loading.prepare_flashinfer_moe(bank)
    assert bank.flashinfer is None and bank.W_down.numel()


@pytest.mark.parametrize("precision", ["bf16", "fp8", "mxfp8", "nvfp4"])
def test_rank_local_pack_and_reuse(monkeypatch, precision):
    bank = _bank()
    originals = (bank.W_gate_up, bank.W_down)
    for tensor in (*originals, bank.router.weight, bank.router.expert_bias):
        tensor.copy_(torch.arange(tensor.numel()).reshape_as(tensor))
    expected_down = bank.W_down.clone()
    invocations = []

    @dataclass(frozen=True)
    class Packed:
        router3: torch.Tensor
        experts: tuple[torch.Tensor, ...]
        quantization: str

    def prepare(gate, up, down, router, *, quantization):
        assert quantization == precision
        assert torch.equal(gate.mT, originals[0][:, :16])
        assert torch.equal(up.mT, originals[0][:, 16:])
        assert torch.equal(down.mT, expected_down)
        assert torch.equal(router, bank.router.weight[24:32].view(2, 4, 4))
        return Packed(router.bfloat16(), (gate.clone(), down.mT), quantization)

    def run(x, packed, bias, *, top_k, route_scale):
        assert x.is_contiguous() and top_k == 2 and route_scale == 5.16
        assert torch.equal(bias, bank.router.expert_bias[24:32].view(2, 4))
        assert torch.equal(packed.experts[1], expected_down)
        invocations.append(packed)
        return x

    monkeypatch.setattr(flashinfer_moe, "require_flashinfer", lambda: (prepare, run))
    weight_loading.prepare_flashinfer_moe(bank, precision)
    assert all(param.untyped_storage().nbytes() == 0 for param in originals)
    assert not hasattr(bank, "W_gate_up") and not hasattr(bank, "W_down")
    assert not bank.flashinfer.state_dict()
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook

    buffers = dict(bank.flashinfer.named_buffers())
    for buffer in buffers.values():
        assert not buffer.is_inference()
    shards, metadata = DistributedLayerwiseOffloadHook._shard_and_pin({}, buffers, 1, 0, False)
    assert {entry["name"] for entries in metadata.values() for entry in entries} == set(buffers)
    for dtype, entries in metadata.items():
        for entry in entries:
            view = shards[dtype].as_strided(entry["shape"], entry["stride"], entry["offset"])
            assert torch.equal(view, buffers[entry["name"]])

    x = torch.randn(3, 4, 4, dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(RuntimeError, match="eager CUDA"):
        bank._local_experts(x)
    monkeypatch.setattr(model, "_optimized_kernels_enabled", lambda _: True)
    for _ in range(2):
        assert torch.equal(bank._local_experts(x), x)
    assert invocations[0] is invocations[1]
    with pytest.raises(RuntimeError, match="already packed"):
        weight_loading.prepare_flashinfer_moe(bank)
    bank.to("meta")
    assert all(t.is_meta for t in bank.flashinfer.pairs[0].packed.experts)
    assert bank.flashinfer.pairs[0].packed.router3.is_meta
    assert bank.flashinfer.pairs[0].packed.quantization == precision


def test_flashinfer_requires_immutable_weights(monkeypatch):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            ulysses_degree=8, sequence_parallel_size=8, tensor_parallel_size=1, use_hsdp=False
        ),
        dtype=torch.bfloat16,
        enforce_eager=True,
        quantization_config=None,
        weight_transfer_config=None,
        lora_application="runtime",
        lora_path=None,
        enable_sleep_mode=False,
        enable_broadcast_weight_load=False,
        host_weight_runtime_mode="disabled",
    )
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(flashinfer_moe, "require_flashinfer", lambda: None)
    device = SimpleNamespace(major=9, minor=0)
    monkeypatch.setattr(current_omni_platform, "get_device_capability", lambda: device)
    weight_loading.validate_flashinfer_moe(config)
    weight_loading.validate_flashinfer_moe(config, "fp8")
    weight_loading.validate_flashinfer_moe(config, "mxfp8")
    with pytest.raises(ValueError, match="requires SM100"):
        weight_loading.validate_flashinfer_moe(config, "nvfp4")
    device.major = 12
    monkeypatch.delenv("MAGI2_NVFP4_PROTECT_NONVIDEO", raising=False)
    weight_loading.validate_flashinfer_moe(config, "nvfp4")
    weight_loading.validate_flashinfer_moe(config, "mxfp8")
    monkeypatch.setenv("MAGI2_NVFP4_PROTECT_NONVIDEO", "1")
    with pytest.raises(ValueError, match="W4A16 requires SM100"):
        weight_loading.validate_flashinfer_moe(config, "nvfp4")
    weight_loading.validate_flashinfer_moe(config, "fp8")
    device.major = 10
    weight_loading.validate_flashinfer_moe(config, "nvfp4")
    weight_loading.validate_flashinfer_moe(config, "mxfp8")
    with pytest.raises(ValueError, match="expert precision"):
        weight_loading.validate_flashinfer_moe(config, "int8")
    config.weight_transfer_config = {}
    with pytest.raises(ValueError, match="immutable"):
        weight_loading.validate_flashinfer_moe(config)
    config.weight_transfer_config = None
    for size in (1, 2, 4, 8):
        config.parallel_config.ulysses_degree = config.parallel_config.sequence_parallel_size = size
        weight_loading.validate_flashinfer_moe(config)
    for ulysses, sequence in ((4, 8), (3, 3)):
        config.parallel_config.ulysses_degree = ulysses
        config.parallel_config.sequence_parallel_size = sequence
        with pytest.raises(ValueError, match="Ulysses"):
            weight_loading.validate_flashinfer_moe(config)


@pytest.mark.parametrize(
    "scheme,precision", [("fp8_per_channel", "fp8"), ("mxfp8", "mxfp8"), ("nvfp4_per_token", "nvfp4")]
)
def test_online_moe_only(scheme, precision):
    from vllm_omni.quantization.factory import build_quant_config

    config = SimpleNamespace(quantization_config=build_quant_config({"moe": scheme}))
    assert weight_loading.flashinfer_precision(config) == precision
    config.quantization_config = build_quant_config({"linear": "fp8_per_channel", "moe": scheme})
    with pytest.raises(ValueError, match="only moe"):
        weight_loading.flashinfer_precision(config)
    config.quantization_config = None
    assert weight_loading.flashinfer_precision(config) is None
    config.moe_backend = "flashinfer_cutedsl"
    assert weight_loading.flashinfer_precision(config) == "bf16"


def test_diffusion_fp8_keeps_native_weights():
    from vllm_omni.quantization import build_quant_config

    config = SimpleNamespace(quantization_config=build_quant_config({"method": "fp8"}))
    assert weight_loading.flashinfer_precision(config) is None
    assert weight_loading._online_experts(config.quantization_config) == "fp8"


@pytest.mark.parametrize("size", [1, 2, 4])
def test_nvfp4_head_pairs_after_offload(monkeypatch, size):
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook

    config = model.Magi2MoEConfig(num_experts=4, top_k=2, expert_intermediate_size=16)
    group = Magi2ParallelGroup(None, size, size - 1)
    bank = model.Magi2MultiHeadMoE(64, config, ep_group=group).eval().requires_grad_(False)
    for tensor in (bank.W_gate_up, bank.W_down, bank.router.expert_bias, bank.router.weight):
        tensor.copy_(torch.arange(tensor.numel()).reshape_as(tensor))
    local = bank.local_heads
    start = bank.head_start * 4
    prepared: list[int] = []

    @dataclass(frozen=True)
    class Packed:
        router3: torch.Tensor
        experts: tuple[torch.Tensor, ...]

    def prepare(gate, up, down, router, *, quantization):
        i = len(prepared) * 8
        assert torch.equal(gate.mT, bank.W_gate_up[i : i + 8, :16])
        assert torch.equal(up.mT, bank.W_gate_up[i : i + 8, 16:])
        assert torch.equal(down.mT, bank.W_down[i : i + 8])
        assert torch.equal(router.flatten(0, 1), bank.router.weight[start + i : start + i + 8])
        prepared.append(i)
        return Packed(router.bfloat16(), (torch.ones(1),))

    def run(x, packed, bias, **kwargs):
        assert packed.experts[0].data_ptr() % 16 == 0
        return x + bias[:, :1]

    monkeypatch.setattr(flashinfer_moe, "require_flashinfer", lambda: (prepare, run))
    weight_loading.prepare_flashinfer_moe(bank, "nvfp4")
    assert len(prepared) == local // 2
    buffers = dict(bank.flashinfer.named_buffers())
    shards, meta = DistributedLayerwiseOffloadHook._shard_and_pin({}, buffers, 1, 0, False)
    for dtype, entries in meta.items():
        for entry in entries:
            buffers[entry["name"]].data = shards[dtype].as_strided(entry["shape"], entry["stride"], entry["offset"])
    x = torch.randn(3, local, 4)
    assert torch.equal(bank.flashinfer(x), x + bank.router.expert_bias[start::4, None])


@pytest.fixture(params=[1, 2, 4, 8])
def nvfp4_experts(monkeypatch, request):
    from vllm_omni.diffusion.models.magi2.layers.cuda import protected_nvfp4

    @dataclass(frozen=True)
    class Packed:
        router3: torch.Tensor
        experts: tuple[torch.Tensor, ...]

    def prepare(gate, up, down, router, *, quantization):
        assert quantization == "nvfp4"
        return Packed(router, (torch.ones(4),))

    def run(x, packed, bias, *, top_k, route_scale):
        assert len(x) > 0
        return x + 1

    def protected(x, probs, ids):
        assert len(x) > 0
        assert torch.equal(probs, x.transpose(0, 1)) and torch.equal(ids, probs)
        return x + 2

    monkeypatch.setattr(flashinfer_moe, "require_flashinfer", lambda: (prepare, run))
    monkeypatch.setattr(protected_nvfp4, "ProtectedExperts", lambda gate, up, down: protected)
    config = model.Magi2MoEConfig(num_experts=4, top_k=2, expert_intermediate_size=16)
    group = Magi2ParallelGroup(None, request.param, request.param - 1)
    bank = model.Magi2MultiHeadMoE(64, config, ep_group=group).eval().requires_grad_(False)
    return bank


@pytest.mark.parametrize("video_rows", [0, 2, 4])
def test_nvfp4_protects_nonvideo_suffix(monkeypatch, nvfp4_experts, video_rows):
    monkeypatch.setenv("MAGI2_NVFP4_PROTECT_NONVIDEO", "1")
    experts = flashinfer_moe.FlashInferExperts(nvfp4_experts, "nvfp4")
    x = torch.arange(16 * nvfp4_experts.local_heads, dtype=torch.bfloat16).view(4, -1, 4)

    def route(other):
        assert len(other) > 0 and torch.equal(other, x[video_rows:])
        return other.transpose(0, 1), other.transpose(0, 1)

    out = experts(x, video_rows=video_rows, route=route)
    assert torch.equal(out, torch.cat((x[:video_rows] + 1, x[video_rows:] + 2)))


def test_nvfp4_video_rows_validation_and_default(monkeypatch, nvfp4_experts):
    x = torch.zeros(4, nvfp4_experts.local_heads, 4, dtype=torch.bfloat16)
    monkeypatch.delenv("MAGI2_NVFP4_PROTECT_NONVIDEO", raising=False)
    default = flashinfer_moe.FlashInferExperts(nvfp4_experts, "nvfp4")
    assert default.protected is None and torch.equal(default(x), x + 1)

    monkeypatch.setenv("MAGI2_NVFP4_PROTECT_NONVIDEO", "1")
    experts = flashinfer_moe.FlashInferExperts(nvfp4_experts, "nvfp4")
    for rows in (None, -1, len(x) + 1):
        with pytest.raises(ValueError):
            experts(x, video_rows=rows, route=lambda _: (2, 3))

    with pytest.raises(ValueError, match="local router"):
        experts(x, video_rows=2)


def test_mixed_route_after_packing(monkeypatch, nvfp4_experts):
    monkeypatch.setenv("MAGI2_NVFP4_PROTECT_NONVIDEO", "1")
    monkeypatch.setattr(model, "_optimized_kernels_enabled", lambda _: True)
    bank = nvfp4_experts
    x = torch.arange(16 * bank.local_heads, dtype=torch.bfloat16).view(4, -1, 4)
    weight_loading.prepare_flashinfer_moe(bank, "nvfp4")
    assert not hasattr(bank, "W_gate_up") and not hasattr(bank, "W_down")
    seen = []

    def route(tail):
        seen.append(tail)
        return tail.transpose(0, 1), tail.transpose(0, 1)

    monkeypatch.setattr(bank, "_route", route)
    out = bank._local_experts(x, video_rows=3)
    assert torch.equal(out, torch.cat((x[:3] + 1, x[3:] + 2)))
    assert len(seen) == 1 and torch.equal(seen[0], x[3:])
