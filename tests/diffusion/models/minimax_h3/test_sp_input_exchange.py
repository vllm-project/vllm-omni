# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.npu.sp_input_exchange import (
    InputExchange,
    _gather_rows,
    rank_head_slice,
    supports_input_exchange,
)
from vllm_omni.diffusion.offloader.config import resolve_offload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def npu(monkeypatch):
    device = Mock()
    device.get_device_name.return_value = "Ascend910_9392"
    monkeypatch.setattr(torch, "npu", device, raising=False)
    return device


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"ulysses_degree": 4}, True),
        ({"ulysses_degree": 8}, False),
        ({"ulysses_degree": 1}, False),
        ({"ring_degree": 2}, False),
        ({"allgather_degree": 2}, False),
        ({"tensor_parallel_size": 2}, True),
        ({"tensor_parallel_size": 4}, False),
        ({"tensor_parallel_size": 2, "ulysses_degree": 4}, False),
        ({"ulysses_mode": "advanced_uaa"}, False),
        ({"use_hsdp": True}, False),
    ],
)
def test_strict_ulysses_policy(change, expected, tmp_path, npu):
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(ulysses_degree=2),
        diffusion_offload_config={"mode": "layer", "components": ["text_encoder"]},
    )
    for name, value in change.items():
        setattr(config.parallel_config, name, value)
    assert supports_input_exchange(config, resolve_offload(config), "int8") is expected
    assert npu.current_device.called is expected


@pytest.mark.parametrize(
    ("options", "quant", "soc"),
    [
        ({}, None, None),
        ({}, "fp8", None),
        ({}, "int8", "Ascend910B4"),
        ({"model_class_name": "MiniMaxH3ImagePipeline"}, "int8", None),
        ({"enforce_eager": False}, "int8", None),
        ({"lora_path": "adapter"}, "int8", None),
        ({"additional_config": {"minimax_h3_sp_input_exchange": False}}, "int8", None),
        ({"additional_config": {"minimax_h3_file_backed_offload": True}}, "int8", None),
        (
            {"diffusion_offload_config": {"mode": "layer", "components": ["dit", "text_encoder"]}},
            "int8",
            None,
        ),
        (
            {
                "diffusion_offload_config": {
                    "mode": "layer",
                    "components": ["dit"],
                    "layer_options": {"dit": {"weight_transfer": "allgather"}},
                }
            },
            "int8",
            None,
        ),
    ],
)
def test_model_policy_falls_back(options, quant, soc, tmp_path, npu):
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        parallel_config=DiffusionParallelConfig(ulysses_degree=2),
        **({"model_class_name": "MiniMaxH3Pipeline", "enforce_eager": True} | options),
    )
    if soc is not None:
        npu.get_device_name.return_value = soc
    assert not supports_input_exchange(config, resolve_offload(config), quant)
    assert npu.current_device.called is (soc is not None)


def _check_sp_exchange(rank, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        group = dist.group.WORLD
        _check_group_decisions(rank, group)
        rows = torch.arange(24, dtype=torch.int8).reshape(8, 3) - 12
        token_scale = torch.arange(1, 9, dtype=torch.float32) / 8
        weights = torch.arange(36).reshape(3, 12).float() - 18
        local_rows = rows.chunk(2)[rank]
        local_scales = token_scale.chunk(2)[rank]
        full = _gather_rows(local_rows, group).float()
        scales = _gather_rows(local_scales, group)
        local_heads = rank_head_slice(weights, 4, rank, 2, 1)
        projected = (full @ local_heads * scales[:, None]).reshape(8, 3, 2, 1)
        reference = (local_rows.float() @ weights * local_scales[:, None]).reshape(4, 3, 4, 1)
        for slot in range(3):
            restored = InputExchange.restore(projected[:, slot], group)
            torch.testing.assert_close(restored, reference[:, slot], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo CPU backend")
def test_token_scales_and_inverse_exchange_across_two_ranks(tmp_path):
    torch.multiprocessing.spawn(_check_sp_exchange, ((tmp_path / "init").as_uri(),), nprocs=2)


@pytest.mark.parametrize(
    ("overrides", "enabled"),
    [
        ({"packed_total": 4095}, False),
        ({"packed_total": 4096}, True),
        ({"packed_total": 37760}, True),
        ({"packed_total": 37761}, False),
        ({"num_requests": 2}, False),
        ({"has_reference": True}, False),
        ({"has_control": True}, False),
        ({"has_vdn": True}, False),
        ({"rope": None}, False),
    ],
)
def test_request_dispatch_boundaries(overrides, enabled):
    options = dict(
        rope=torch.empty(1),
        packed_total=8192,
        num_requests=1,
        has_reference=False,
        has_control=False,
        has_vdn=False,
    )
    exchange = InputExchange.for_request(**(options | overrides))
    assert (exchange is not None) is enabled


def _layer(group, heads=28):
    from vllm.model_executor.layers.linear import QKVParallelLinear

    from vllm_omni.quantization.int8_config import NPUInt8LinearMethod

    strategy = SimpleNamespace(
        name="ulysses",
        ce_overlap_chunks=0,
        _ulysses_a2a_permute=False,
        _packed_qkv=False,
        _use_sync=False,
        _scatter_idx=2,
        _gather_idx=1,
        _ulysses_pg=group,
    )
    attention = SimpleNamespace(
        _has_custom_attention=False,
        _scheduler_paged_kv=False,
        is_paged_kv_active=lambda: False,
        _effective_kv_cache_dtype=lambda: None,
        attention_execution=SimpleNamespace(strategy_enabled=False),
        effective_attention=lambda: (None, SimpleNamespace(get_name=lambda: "FLASH_ATTN"), None),
        _get_active_parallel_strategy=lambda: strategy,
        _run_local_attention=Mock(),
    )
    proj = Mock(spec=QKVParallelLinear)
    proj.quant_method = Mock(spec=NPUInt8LinearMethod)
    proj.bias = None
    generator = torch.Generator().manual_seed(11925)
    proj.weight = torch.randint(-16, 16, (4, 3 * heads * 128), generator=generator, dtype=torch.int8)
    proj.weight_scale = torch.rand(3 * heads * 128, generator=generator)
    return SimpleNamespace(
        qkv_proj=proj,
        attention=attention,
        total_num_heads=56,
        num_heads=heads,
        num_kv_heads=heads,
        head_dim=128,
        to_gate_compress=None,
        vdn=None,
        q_norm=SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-5),
        k_norm=SimpleNamespace(weight=torch.ones(128)),
    )


def test_exchanged_heads_run_local_attention_with_one_batch_axis():
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention

    layer = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    torch.nn.Module.__init__(layer)
    layer.attention = Mock(use_ring=False)
    layer.attention.effective_attention.return_value = (None, Mock(), None)
    q, k, v = torch.randn(3, 8, 14, 128)
    layer.attention._run_local_attention.return_value = v.unsqueeze(0)
    output = layer._run_packed_attention(
        q, k, v, cu_seqlens=torch.tensor([0, 8]), max_seqlen=8, packed_total=8, local_heads=True
    )
    layer.attention.assert_not_called()
    layer.attention._run_local_attention.assert_called_once()
    query, key, value, metadata = layer.attention._run_local_attention.call_args.args
    for actual, expected in zip((query, key, value), (q, k, v), strict=True):
        torch.testing.assert_close(actual, expected.unsqueeze(0))
    assert "qkv_head_partitions" not in metadata.extra
    torch.testing.assert_close(output, v)


def test_private_attention_contract_fails_closed():
    group = object()
    layer = _layer(group)
    assert InputExchange._compatible(layer, 4, group)
    assert not InputExchange._compatible(layer, 4, object())
    for owner in (layer.attention, layer.attention._get_active_parallel_strategy()):
        for key, value in list(vars(owner).items()):
            delattr(owner, key)
            assert not InputExchange._compatible(layer, 4, group), key
            setattr(owner, key, value)
    layer.attention.attention_execution.strategy_enabled = True
    assert not InputExchange._compatible(layer, 4, group)
    layer.attention.attention_execution.strategy_enabled = False
    layer.attention._get_active_parallel_strategy = None
    assert not InputExchange._compatible(layer, 4, group)


def test_projection_rejects_missing_or_incompatible_scales():
    group = object()
    layer = _layer(group)
    layer.qkv_proj.weight_scale = layer.qkv_proj.weight_scale[:-1]
    assert not InputExchange._compatible(layer, 4, group)
    del layer.qkv_proj.weight_scale
    assert not InputExchange._compatible(layer, 4, group)


@torch.no_grad()
def _check_group_decisions(rank, group):
    from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention

    hidden = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.bfloat16,
        ndim=2,
        shape=(2048, 4),
        new_tensor=torch.empty(0).new_tensor,
    )
    blocks = [SimpleNamespace(attn=_layer(group, heads=56)) for _ in range(2)]
    last = blocks[-1].attn.attention
    candidate = InputExchange(torch.empty(2048, 96, dtype=torch.bfloat16))
    assert InputExchange.agree(candidate, blocks, hidden, group, None) is candidate
    assert candidate.group is group
    assert InputExchange.agree(None, blocks, hidden, group, None) is None

    with pytest.raises(RuntimeError, match="differs across TP/SP ranks"):
        InputExchange.agree(candidate if rank else None, blocks, hidden, group, None)
    hidden.dtype = torch.float32 if rank else torch.bfloat16
    with pytest.raises(RuntimeError, match="differs across TP/SP ranks"):
        InputExchange.agree(candidate, blocks, hidden, group, None)
    hidden.dtype = torch.bfloat16
    rows = 2048 + 32 * rank
    hidden.shape = (rows, 4)
    with pytest.raises(RuntimeError, match="differs across TP/SP ranks"):
        InputExchange.agree(InputExchange(torch.empty(rows, 96, dtype=torch.bfloat16)), blocks, hidden, group, None)
    hidden.shape = (2048, 4)
    sp = SimpleNamespace(ulysses_group=group, ulysses_world_size=2, ring_world_size=1, ulysses_rank=rank)
    strategy = UlyssesParallelAttention(sp, 2, 1, False)
    last._get_active_parallel_strategy = lambda: strategy
    strategy._packed_qkv = bool(rank)
    with pytest.raises(RuntimeError, match="differs across TP/SP ranks"):
        InputExchange.agree(candidate, blocks, hidden, group, None)
    for packed in (False, True):
        strategy._packed_qkv = packed
        assert InputExchange.agree(candidate if packed else None, blocks, hidden, group, None) is None
        q = torch.arange(48, dtype=torch.float32).reshape(1, 4, 4, 3) + rank * 100
        heads, k, v, _, ctx = strategy.pre_attention(q, q + 1, q + 2, None)
        assert ctx.use_packed_qkv == packed
        torch.testing.assert_close(k, heads + 1)
        torch.testing.assert_close(v, heads + 2)
        torch.testing.assert_close(strategy.post_attention(heads, ctx), q)


@torch.no_grad()
def _check_replica(rank, init_method):
    from vllm_omni.diffusion.models.minimax_h3.quality_policy import MiniMaxH3QualityPolicy

    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=60))
    try:
        sp = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])][rank % 2]
        tp = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])][rank // 2]
        hidden = SimpleNamespace(
            device=SimpleNamespace(type="npu"),
            dtype=torch.bfloat16,
            ndim=2,
            shape=(2048, 4),
            new_tensor=torch.empty(0).new_tensor,
        )
        blocks = [SimpleNamespace(attn=_layer(sp))]
        wrapped = [SimpleNamespace(transformer_blocks=blocks)]
        policy = MiniMaxH3QualityPolicy(SimpleNamespace(cache_backend="none"))
        candidate = InputExchange(torch.empty(2048, 96, dtype=torch.bfloat16))
        for quality in ("lossless", "high", "lossless"):
            plan = policy.resolve(quality=quality, num_inference_steps=50)
            current = wrapped if plan.cache_dit is not None else blocks
            decision = InputExchange.agree(candidate, current, hidden, sp, tp)
            assert decision is (None if quality == "high" else candidate)

        for current, width in (
            (wrapped if rank == 0 else blocks, 96),
            (wrapped if rank % 2 == 0 else blocks, 96),
            (blocks, 96 + 32 * (rank % 2)),
        ):
            with pytest.raises(RuntimeError, match="differs across TP/SP ranks"):
                InputExchange.agree(
                    InputExchange(torch.empty(2048, width, dtype=torch.bfloat16)), current, hidden, sp, tp
                )
        assert InputExchange.agree(candidate, blocks, hidden, sp, tp) is candidate
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the Gloo CPU backend")
def test_tp2_sp2_replica_agreement(tmp_path):
    torch.multiprocessing.spawn(_check_replica, ((tmp_path / "init").as_uri(),), nprocs=4)


@pytest.mark.parametrize(
    ("tp", "sp", "rank"), [(tp, sp, rank) for tp, sp in [(1, 2), (1, 4), (2, 2)] for rank in range(sp)]
)
def test_project_preserves_head_shards_and_reuses_rope(monkeypatch, tp, sp, rank):
    from vllm_omni.diffusion.models.minimax_h3.npu import sp_input_exchange as mod

    group = object()
    heads = 56 // tp
    local_heads = heads // sp
    layer = _layer(group, heads)
    assert InputExchange._compatible(layer, 4, group)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.bfloat16)
    rope = torch.zeros(1, 96, dtype=torch.bfloat16)
    exchange = InputExchange(rope)
    exchange.group = group
    gathered = []
    full_rows = (x + torch.arange(sp)[:, None]).to(torch.int8)
    token_scales = torch.arange(sp).float() + 2

    def gather(local, pg):
        assert pg is group
        gathered.append(local)
        return torch.cat([local + i for i in range(sp)])

    def matmul(rows, weight, scale, *, pertoken_scale, output_dtype):
        assert output_dtype == x.dtype
        assert torch.equal(pertoken_scale, token_scales)
        assert torch.equal(rows, full_rows)
        assert torch.equal(weight, layer.qkv_proj.weight.view(4, 3, sp, -1)[:, :, rank].reshape(4, -1))
        assert torch.equal(scale, layer.qkv_proj.weight_scale.view(3, sp, -1)[:, rank].flatten())
        return ((rows.float() @ weight.float()) * scale * pertoken_scale[:, None]).to(x.dtype)

    def split(y, qn, kn, table, eps, **kwargs):
        assert kwargs == dict(num_heads=local_heads, num_kv_heads=local_heads, head_dim=128)
        assert torch.equal(table, rope + torch.arange(sp)[:, None])
        return (*y.reshape(sp, 3, local_heads, 128).unbind(1), None, None)

    ops = SimpleNamespace(npu_dynamic_quant=lambda t: (t.to(torch.int8), torch.tensor([2.0])), npu_quant_matmul=matmul)
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    monkeypatch.setattr(dist, "get_world_size", lambda pg: sp)
    monkeypatch.setattr(dist, "get_rank", lambda pg: rank)
    monkeypatch.setattr(mod, "_gather_rows", gather)
    monkeypatch.setattr(mod, "fused_qkv_split_norm_rope", split)
    projected = full_rows.float() @ layer.qkv_proj.weight.float()
    ref = (projected * layer.qkv_proj.weight_scale * token_scales[:, None]).to(x.dtype).reshape(sp, 3, heads, 128)
    for _ in range(2):
        q, k, v, pg = exchange.project(layer, x)
        assert pg is group
        torch.testing.assert_close(torch.stack((q, k, v), dim=1), ref.chunk(sp, dim=2)[rank], rtol=0, atol=0)
    assert len(gathered) == 5 and sum(t is rope for t in gathered) == 1
