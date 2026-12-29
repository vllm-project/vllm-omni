# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""TP binding tests for fused QKV / merged-column LoRA weights.

Regression test for runtime PEFT adapters on TP>1 models: PEFT checkpoints
store LoRA-B rows for the *global* fused output, while vLLM's
``MergedQKVParallelLinearWithLoRA.output_slices`` is rank-local.  The manager
must split B on the global Q/K/V widths (excluding replicated KV heads) and let
the wrapper select this rank's rows.  These tests use real vLLM linear and LoRA
layer classes on CPU; only the TP world-size/rank getters are patched.
"""

from __future__ import annotations

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear

from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _PEFTHelper:
    """Minimal PEFT helper surface used by ``_replace_layers_with_lora``."""

    def __init__(self, rank: int, target_modules: list[str]):
        self.r = rank
        self.target_modules = target_modules


class _LoRAModel:
    """Minimal LoRAModel surface used by ``_bind_adapter_weights``."""

    def __init__(self, adapter_id: int, loras: dict[str, LoRALayerWeights]):
        self.id = adapter_id
        self.loras = loras

    def get_lora(self, name: str) -> LoRALayerWeights | None:
        return self.loras.get(name)


def _patch_tp(monkeypatch, tp_size: int, tp_rank: int) -> None:
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: tp_rank)


def _cpu_unquantized_gemm(_layer, inputs, weight, bias=None):
    return torch.nn.functional.linear(inputs, weight, bias)


def _patch_cpu_gemm(monkeypatch) -> None:
    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda *_args, **_kwargs: _cpu_unquantized_gemm)


def _build_pipeline(qkv_layer=None, fc1_layer=None) -> torch.nn.Module:
    pipeline = torch.nn.Module()
    pipeline.transformer = torch.nn.Module()
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.mlp = torch.nn.Module()
    if qkv_layer is not None:
        block.attn.qkv_proj = qkv_layer
    if fc1_layer is not None:
        block.mlp.fc1 = fc1_layer
    pipeline.transformer.blocks = torch.nn.ModuleList([block])
    return pipeline


def _activate(manager: DiffusionLoRAManager, loras: dict[str, LoRALayerWeights], scale: float = 1.0) -> None:
    manager._registered_adapters = {1: _LoRAModel(1, loras)}
    manager._activate_adapter(1, scale)


def _init_base_weight(layer: torch.nn.Module, *, std: float = 0.02) -> None:
    with torch.no_grad():
        layer.weight.normal_(mean=0.0, std=std)


@pytest.mark.parametrize(
    ("hidden_size", "head_size", "total_num_heads", "total_num_kv_heads", "v_head_size", "tp_size"),
    [
        pytest.param(5376, 128, 56, 56, None, 4, id="h3-mha-tp4"),
        pytest.param(32, 4, 8, 2, None, 4, id="gqa-replicated-kv-tp4"),
        pytest.param(64, 8, 8, 8, None, 2, id="mha-tp2"),
        pytest.param(64, 8, 8, 8, None, 1, id="mha-tp1"),
    ],
)
def test_qkv_fused_lora_global_b_shards_per_rank(
    monkeypatch,
    hidden_size: int,
    head_size: int,
    total_num_heads: int,
    total_num_kv_heads: int,
    v_head_size: int | None,
    tp_size: int,
):
    rank = 8
    scale = 0.5
    v_width = v_head_size if v_head_size is not None else head_size

    global_slices = (
        total_num_heads * head_size,
        total_num_kv_heads * head_size,
        total_num_kv_heads * v_width,
    )
    total_out = sum(global_slices)
    torch.manual_seed(1234)
    lora_a = torch.randn(rank, hidden_size) * 0.1
    lora_b = torch.randn(total_out, rank) * 0.05

    kv_heads_per_rank = 1 if tp_size >= total_num_kv_heads else total_num_kv_heads // tp_size
    kv_replicas = 1 if tp_size < total_num_kv_heads else tp_size // total_num_kv_heads
    q_local = (total_num_heads // tp_size) * head_size
    k_local = kv_heads_per_rank * head_size
    v_local = kv_heads_per_rank * v_width
    local_slices = (q_local, k_local, v_local)

    _patch_cpu_gemm(monkeypatch)
    for tp_rank in range(tp_size):
        _patch_tp(monkeypatch, tp_size, tp_rank)
        with set_current_vllm_config(VllmConfig()):
            qkv = linear.QKVParallelLinear(
                hidden_size=hidden_size,
                head_size=head_size,
                total_num_heads=total_num_heads,
                total_num_kv_heads=total_num_kv_heads,
                v_head_size=v_head_size,
                bias=False,
                return_bias=True,
                params_dtype=torch.float32,
            )
        pipeline = _build_pipeline(qkv_layer=qkv)
        manager = DiffusionLoRAManager(
            pipeline=pipeline,
            device=torch.device("cpu"),
            dtype=torch.float32,
            max_cached_adapters=1,
        )
        manager._replace_layers_with_lora(_PEFTHelper(rank, ["qkv_proj"]))
        lora_layer = manager._lora_modules["transformer.blocks.0.attn.qkv_proj"]
        assert lora_layer.n_slices == 3
        assert tuple(lora_layer.output_slices) == local_slices
        assert lora_layer.base_layer.num_kv_head_replicas == kv_replicas

        _init_base_weight(lora_layer.base_layer)
        lora = LoRALayerWeights(
            module_name="transformer.blocks.0.attn.qkv_proj",
            rank=rank,
            lora_alpha=rank,
            lora_a=lora_a.clone(),
            lora_b=lora_b.clone(),
        )
        _activate(manager, {"transformer.blocks.0.attn.qkv_proj": lora}, scale=scale)

        qkv_shard = tp_rank
        kv_shard = tp_rank // kv_replicas
        shards = (qkv_shard, kv_shard, kv_shard)
        expected_b_locals = []
        g_start = 0
        for global_width, local_width, shard_id in zip(global_slices, local_slices, shards):
            expected = lora_b[g_start : g_start + global_width][shard_id * local_width : (shard_id + 1) * local_width]
            expected_b_locals.append(expected)
            stored_b = lora_layer.lora_b_stacked[len(expected_b_locals) - 1][0, 0, :local_width, :rank]
            torch.testing.assert_close(stored_b, expected * scale, rtol=0, atol=0)
            stored_a = lora_layer.lora_a_stacked[len(expected_b_locals) - 1][0, 0, :rank, :hidden_size]
            torch.testing.assert_close(stored_a, lora_a, rtol=0, atol=0)
            g_start += global_width
        assert lora_layer._diffusion_lora_active_slices == (True, True, True)

        x = torch.randn(2, hidden_size)
        with torch.no_grad():
            base_out, _ = lora_layer.base_layer(x)
            wrapped_out = lora_layer.apply(x)
            buffer = x @ lora_a.t()
            expected_delta = torch.cat(
                [buffer @ (expected_b * scale).t() for expected_b in expected_b_locals],
                dim=-1,
            )
        torch.testing.assert_close(wrapped_out, base_out + expected_delta, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("output_sizes", "tp_size"),
    [
        pytest.param([16, 24], 4, id="uneven-tp4"),
        pytest.param([8, 16], 2, id="tp2"),
    ],
)
def test_merged_column_fused_lora_still_binds_global_rows(monkeypatch, output_sizes, tp_size):
    """MergedColumnParallelLinear keeps its global-row split and TP slicing."""
    rank = 8
    scale = 0.5
    hidden_size = 32
    torch.manual_seed(4321)
    lora_a = torch.randn(rank, hidden_size) * 0.1
    lora_b = torch.randn(sum(output_sizes), rank) * 0.05

    _patch_cpu_gemm(monkeypatch)
    for tp_rank in range(tp_size):
        _patch_tp(monkeypatch, tp_size, tp_rank)
        with set_current_vllm_config(VllmConfig()):
            fc1 = linear.MergedColumnParallelLinear(
                hidden_size,
                list(output_sizes),
                bias=False,
                gather_output=False,
                return_bias=True,
                params_dtype=torch.float32,
            )
        pipeline = _build_pipeline(fc1_layer=fc1)
        manager = DiffusionLoRAManager(
            pipeline=pipeline,
            device=torch.device("cpu"),
            dtype=torch.float32,
            max_cached_adapters=1,
        )
        manager._replace_layers_with_lora(_PEFTHelper(rank, ["fc1"]))
        lora_layer = manager._lora_modules["transformer.blocks.0.mlp.fc1"]
        assert lora_layer.n_slices == len(output_sizes)
        local_slices = tuple(size // tp_size for size in output_sizes)
        assert tuple(lora_layer.output_slices) == local_slices

        _init_base_weight(lora_layer.base_layer)
        lora = LoRALayerWeights(
            module_name="transformer.blocks.0.mlp.fc1",
            rank=rank,
            lora_alpha=rank,
            lora_a=lora_a.clone(),
            lora_b=lora_b.clone(),
        )
        _activate(manager, {"transformer.blocks.0.mlp.fc1": lora}, scale=scale)

        expected_b_locals = []
        g_start = 0
        for local_width in local_slices:
            expected = lora_b[g_start : g_start + local_width * tp_size][
                tp_rank * local_width : (tp_rank + 1) * local_width
            ]
            expected_b_locals.append(expected)
            stored_b = lora_layer.lora_b_stacked[len(expected_b_locals) - 1][0, 0, :local_width, :rank]
            torch.testing.assert_close(stored_b, expected * scale, rtol=0, atol=0)
            g_start += local_width * tp_size

        x = torch.randn(2, hidden_size)
        with torch.no_grad():
            base_out, _ = lora_layer.base_layer(x)
            wrapped_out = lora_layer.apply(x)
            buffer = x @ lora_a.t()
            expected_delta = torch.cat(
                [buffer @ (expected_b * scale).t() for expected_b in expected_b_locals],
                dim=-1,
            )
        torch.testing.assert_close(wrapped_out, base_out + expected_delta, rtol=1e-4, atol=1e-4)


def test_qkv_interleaved_deinterleave_hook_takes_precedence(monkeypatch):
    """Hunyuan-style deinterleave hook still runs before the global-row split."""
    rank = 8
    scale = 1.0
    hidden_size, head_size, heads, tp_size = 32, 4, 8, 2
    global_slices = (heads * head_size,) * 3
    total_out = sum(global_slices)
    torch.manual_seed(7)
    lora_a = torch.randn(rank, hidden_size) * 0.1
    lora_b = torch.randn(total_out, rank) * 0.05
    calls: list[torch.Tensor] = []

    def deinterleave(b: torch.Tensor) -> torch.Tensor:
        calls.append(b)
        return b.flip(0)

    for tp_rank in range(tp_size):
        _patch_tp(monkeypatch, tp_size, tp_rank)
        with set_current_vllm_config(VllmConfig()):
            qkv = linear.QKVParallelLinear(
                hidden_size=hidden_size,
                head_size=head_size,
                total_num_heads=heads,
                total_num_kv_heads=heads,
                bias=False,
                return_bias=True,
                params_dtype=torch.float32,
            )
        pipeline = _build_pipeline(qkv_layer=qkv)
        pipeline._deinterleave_fused_qkv_lora_b = deinterleave
        manager = DiffusionLoRAManager(
            pipeline=pipeline,
            device=torch.device("cpu"),
            dtype=torch.float32,
            max_cached_adapters=1,
        )
        manager._replace_layers_with_lora(_PEFTHelper(rank, ["qkv_proj"]))
        lora_layer = manager._lora_modules["transformer.blocks.0.attn.qkv_proj"]
        lora = LoRALayerWeights(
            module_name="transformer.blocks.0.attn.qkv_proj",
            rank=rank,
            lora_alpha=rank,
            lora_a=lora_a.clone(),
            lora_b=lora_b.clone(),
        )
        _activate(manager, {"transformer.blocks.0.attn.qkv_proj": lora}, scale=scale)

        deinterleaved = lora_b.flip(0)
        local = tuple(size // tp_size for size in global_slices)
        g_start = 0
        for i, local_width in enumerate(local):
            expected = deinterleaved[g_start : g_start + local_width * tp_size][
                tp_rank * local_width : (tp_rank + 1) * local_width
            ]
            stored_b = lora_layer.lora_b_stacked[i][0, 0, :local_width, :rank]
            torch.testing.assert_close(stored_b, expected * scale, rtol=0, atol=0)
            g_start += local_width * tp_size
    assert len(calls) == tp_size
    assert torch.equal(calls[0], lora_b)


def test_qkv_rejects_divergent_v_head_size(monkeypatch):
    """A fused QKV layer whose V width differs from its head size is rejected."""
    rank = 8
    hidden_size, head_size, heads, tp_size = 32, 4, 8, 2
    _patch_tp(monkeypatch, tp_size, 0)
    with set_current_vllm_config(VllmConfig()):
        qkv = linear.QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=head_size,
            total_num_heads=heads,
            total_num_kv_heads=heads,
            v_head_size=8,
            bias=False,
            return_bias=True,
            params_dtype=torch.float32,
        )
    pipeline = _build_pipeline(qkv_layer=qkv)
    manager = DiffusionLoRAManager(
        pipeline=pipeline,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_cached_adapters=1,
    )
    manager._replace_layers_with_lora(_PEFTHelper(rank, ["qkv_proj"]))
    lora = LoRALayerWeights(
        module_name="transformer.blocks.0.attn.qkv_proj",
        rank=rank,
        lora_alpha=rank,
        lora_a=torch.randn(rank, hidden_size),
        lora_b=torch.randn(heads * head_size * 2 + heads * 8, rank),
    )
    with pytest.raises(ValueError, match="v_head_size"):
        _activate(manager, {"transformer.blocks.0.attn.qkv_proj": lora})


def test_qkv_rejects_rank_local_adapter_rows(monkeypatch):
    """A rank-local B tensor is still rejected, with a clear binding error."""
    rank = 8
    hidden_size, head_size, heads, kv_heads, tp_size = 32, 4, 8, 2, 4
    _patch_tp(monkeypatch, tp_size, 0)
    with set_current_vllm_config(VllmConfig()):
        qkv = linear.QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=head_size,
            total_num_heads=heads,
            total_num_kv_heads=kv_heads,
            bias=False,
            return_bias=True,
            params_dtype=torch.float32,
        )
    pipeline = _build_pipeline(qkv_layer=qkv)
    manager = DiffusionLoRAManager(
        pipeline=pipeline,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_cached_adapters=1,
    )
    manager._replace_layers_with_lora(_PEFTHelper(rank, ["qkv_proj"]))
    lora_layer = manager._lora_modules["transformer.blocks.0.attn.qkv_proj"]
    local_total = sum(lora_layer.output_slices)
    lora = LoRALayerWeights(
        module_name="transformer.blocks.0.attn.qkv_proj",
        rank=rank,
        lora_alpha=rank,
        lora_a=torch.randn(rank, hidden_size),
        lora_b=torch.randn(local_total, rank),
    )
    with pytest.raises(ValueError, match="binding is incomplete"):
        _activate(manager, {"transformer.blocks.0.attn.qkv_proj": lora})
