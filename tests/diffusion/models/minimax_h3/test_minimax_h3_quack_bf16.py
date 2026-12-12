# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regressions for the MiniMax-H3 QuACK gated fc1 gate and the gate/up layout.

The kernel itself needs Hopper and ``quack``; these tests cover the decisions
that route ``fc1`` and the weight permutation the gated kernel relies on, so a
block routed to the wrong path, or a weight permuted into the wrong layout,
fails without a GPU.
"""

import os

import pytest
import torch
from torch import nn
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP
from vllm_omni.diffusion.models.minimax_h3.ops import quack_bf16
from vllm_omni.quantization import quack_setup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _fake_device(monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int] | None) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
    if capability is not None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)


def _fake_quack(monkeypatch: pytest.MonkeyPatch, loaded: bool) -> None:
    monkeypatch.setattr(quack_bf16, "_gemm_interface", nn.Identity() if loaded else False)


@pytest.mark.parametrize(
    "capability, quack_available, expected",
    [
        ((9, 0), True, True),
        ((9, 0), False, False),
        ((10, 0), True, False),
        ((12, 0), True, False),
        ((8, 9), True, False),
        (None, True, False),
    ],
)
def test_auto_gate_requires_hopper_and_quack(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int] | None,
    quack_available: bool,
    expected: bool,
) -> None:
    _fake_device(monkeypatch, capability)
    _fake_quack(monkeypatch, quack_available)
    assert quack_bf16.resolve_options({}).fc1_gated is expected


def test_explicit_enable_without_quack_stays_on_cublas(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_device(monkeypatch, (9, 0))
    _fake_quack(monkeypatch, False)
    assert quack_bf16.resolve_options({quack_bf16.FC1_GATED_CONFIG: True}).fc1_gated is False


def test_explicit_disable_wins_on_hopper(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_device(monkeypatch, (9, 0))
    _fake_quack(monkeypatch, True)
    assert quack_bf16.resolve_options({quack_bf16.FC1_GATED_CONFIG: False}).fc1_gated is False


def test_non_boolean_option_is_rejected() -> None:
    with pytest.raises(ValueError, match=quack_bf16.FC1_GATED_CONFIG):
        quack_bf16.resolve_options({quack_bf16.FC1_GATED_CONFIG: "1"})


def test_interleave_and_deinterleave_round_trip() -> None:
    gate = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    up = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    weight = torch.cat((gate, up), dim=0)
    original = weight.clone()

    quack_bf16.interleave_gate_up_(weight)
    assert torch.equal(weight[0::2], gate)
    assert torch.equal(weight[1::2], up)

    quack_bf16.deinterleave_gate_up_(weight)
    assert torch.equal(weight, original)


def test_interleaved_swiglu_matches_half_split_math() -> None:
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    gate = torch.randn(5, 4)
    up = torch.randn(5, 4)
    expected = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)

    weight = torch.cat((gate, up), dim=0)
    quack_bf16.interleave_gate_up_(weight)
    assert torch.allclose(quack_bf16.gated_swiglu_interleaved(x, weight), expected, atol=1e-5)


def test_gated_op_is_traceable_with_fake_tensors() -> None:
    """The custom operator needs a fake implementation to enter a compiled graph."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(4, 8, device="cuda", dtype=torch.bfloat16)
        weight = torch.empty(6, 8, device="cuda", dtype=torch.bfloat16)
        out = torch.ops.vllm_omni.minimax_h3_quack_gated_swiglu(x, weight)

    assert out.shape == (4, 3)
    assert out.dtype is torch.bfloat16


def test_cache_dir_honours_an_existing_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUACK_CACHE_DIR", "/tmp/keep-me")
    quack_setup.set_cache_dir()
    assert os.environ["QUACK_CACHE_DIR"] == "/tmp/keep-me"


def test_cache_dir_lands_under_the_vllm_cache_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUACK_CACHE_DIR", raising=False)
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/tmp/vllm-cache")
    quack_setup.set_cache_dir()
    assert os.environ["QUACK_CACHE_DIR"] == os.path.join("/tmp/vllm-cache", "vllm_omni", "quack")


def _build_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    layers: int,
    parallel: DiffusionParallelConfig,
    additional_config: dict | None = None,
    lora_application: str | None = None,
):
    """Construct a tiny CPU DiT with QuACK forced on and every linear stubbed out."""
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import (
        _FakeAttention,
        _FakeLinear,
        _small_od_config,
    )
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

    for owner, name in (
        (h3, "ColumnParallelLinear"),
        (h3, "RowParallelLinear"),
        (blocks, "ColumnParallelLinear"),
        (blocks, "MergedColumnParallelLinear"),
        (blocks, "QKVParallelLinear"),
        (blocks, "RowParallelLinear"),
    ):
        monkeypatch.setattr(owner, name, _FakeLinear)
    monkeypatch.setattr(blocks, "Attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(
        quack_bf16,
        "resolve_options",
        lambda config: quack_bf16.MiniMaxH3QuackOptions(fc1_gated=True),
    )

    od_config = _small_od_config()
    od_config.tf_model_config["num_layers"] = layers
    od_config.parallel_config = parallel
    od_config.additional_config = additional_config or {}
    if lora_application is not None:
        od_config.lora_application = lora_application
    return h3.MiniMaxH3DiTModel(od_config)


def _resident_parallel() -> DiffusionParallelConfig:
    return DiffusionParallelConfig(data_parallel_size=1)


def _fc1_gated(model) -> list[bool]:
    return [block.mlp._quack_options.fc1_gated for block in model.blocks]


def test_resident_blocks_enable_the_gated_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_model(monkeypatch, layers=4, parallel=_resident_parallel())
    assert _fc1_gated(model) == [True] * 4


def test_partial_hsdp_disables_the_gated_gemm_on_sharded_blocks_only(monkeypatch: pytest.MonkeyPatch) -> None:
    parallel = DiffusionParallelConfig(data_parallel_size=1, use_hsdp=True, hsdp_shard_size=4, hsdp_shard_layers=2)
    model = _build_model(monkeypatch, layers=4, parallel=parallel)
    assert _fc1_gated(model) == [False, False, True, True]


def test_full_hsdp_disables_the_gated_gemm_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    parallel = DiffusionParallelConfig(data_parallel_size=1, use_hsdp=True, hsdp_shard_size=4, hsdp_shard_layers=-1)
    model = _build_model(monkeypatch, layers=4, parallel=parallel)
    assert _fc1_gated(model) == [False] * 4


def test_file_backed_offload_disables_the_gated_gemm(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_model(
        monkeypatch,
        layers=4,
        parallel=_resident_parallel(),
        additional_config={"minimax_h3_file_backed_offload": True},
    )
    assert _fc1_gated(model) == [False] * 4


def test_merged_lora_keeps_fc1_unpermuted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Merged adapters add [gate; up] deltas into the weight, so rows stay put."""
    model = _build_model(monkeypatch, layers=4, parallel=_resident_parallel(), lora_application="merged")
    assert _fc1_gated(model) == [False] * 4


class _Linear(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, bias: bool = False) -> None:
        super().__init__()
        self.quant_method = UnquantizedLinearMethod()
        self.bias = torch.nn.Parameter(torch.zeros(weight.shape[0])) if bias else None
        self.weight = torch.nn.Parameter(weight, requires_grad=False)


class _LoRA(BaseLayerWithLoRA):
    def __init__(self, base_layer: torch.nn.Module) -> None:
        torch.nn.Module.__init__(self)
        self.base_layer = base_layer


def _mlp(fc1: torch.nn.Module, *, fc1_gated: bool = True) -> MiniMaxH3MLP:
    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp._quack_options = quack_bf16.MiniMaxH3QuackOptions(fc1_gated=fc1_gated)
    mlp._fc1_interleaved = False
    mlp.fc1 = fc1
    return mlp


_ORIGINAL = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0], [30.0, 40.0]], dtype=torch.bfloat16)


def test_sync_layout_permutes_an_eligible_fc1_and_restores_it_otherwise() -> None:
    linear = _Linear(_ORIGINAL.clone())
    mlp = _mlp(linear)

    mlp.sync_fc1_layout()
    assert mlp._fc1_interleaved is True
    assert torch.equal(linear.weight[0::2], _ORIGINAL[:2])
    assert torch.equal(linear.weight[1::2], _ORIGINAL[2:])

    mlp.sync_fc1_layout()
    assert mlp._fc1_interleaved is True

    mlp._quack_options = quack_bf16.DISABLED
    mlp.sync_fc1_layout()
    assert mlp._fc1_interleaved is False
    assert torch.equal(linear.weight, _ORIGINAL)


@pytest.mark.parametrize("wrap", ["lora", "hook"])
def test_sync_layout_restores_fc1_when_an_adapter_or_hook_takes_over(wrap: str) -> None:
    linear = _Linear(_ORIGINAL.clone())
    mlp = _mlp(linear)
    mlp.sync_fc1_layout()

    if wrap == "lora":
        mlp.fc1 = _LoRA(linear)
        weight = linear.weight
    else:
        weight = linear.weight
        handle = linear.register_forward_pre_hook(lambda *_: None)
    try:
        mlp.sync_fc1_layout()
        assert mlp._fc1_interleaved is False
        assert torch.equal(weight, _ORIGINAL)
    finally:
        if wrap == "hook":
            handle.remove()


def test_ineligible_layers_never_take_the_gated_path() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    plain = _Linear(_ORIGINAL.clone())
    wrapped = _LoRA(plain)
    biased = _Linear(_ORIGINAL.clone(), bias=True)
    hooked = _Linear(_ORIGINAL.clone())
    handle = hooked.register_forward_pre_hook(lambda *_: None)
    try:
        assert not quack_bf16.module_eligible(hooked)
        with FakeTensorMode():
            x = torch.empty(2, 2, device="cuda", dtype=torch.bfloat16)
            assert quack_bf16.projection_applicable(plain, x)
            assert not quack_bf16.projection_applicable(wrapped, x)
            assert not quack_bf16.projection_applicable(biased, x)
            assert not quack_bf16.projection_applicable(hooked, x)
        # A CPU tensor never takes the CUDA kernel, even on a supported layer.
        assert not quack_bf16.projection_applicable(plain, torch.zeros(2, 2))
    finally:
        handle.remove()


def test_load_weights_resets_only_reloaded_fc1_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial reload must not re-permute a block whose fc1 kept its paired layout."""
    model = _build_model(monkeypatch, layers=2, parallel=_resident_parallel())
    for block in model.blocks:
        block.mlp._fc1_interleaved = True

    model.load_weights([("blocks.0.attn.out_proj.weight", torch.zeros(1, dtype=torch.bfloat16))])
    assert [block.mlp._fc1_interleaved for block in model.blocks] == [True, True]

    fc1 = model.blocks[0].mlp.fc1.weight
    fc1.weight_loader = lambda param, loaded_weight, shard_id: param.data.copy_(loaded_weight)
    model.load_weights([("blocks.0.mlp.fc1.weight", torch.zeros(2, dtype=torch.bfloat16))])
    assert [block.mlp._fc1_interleaved for block in model.blocks] == [False, True]
