# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.attention.parallel import ulysses
from vllm_omni.diffusion.distributed import packed_qkv
from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _wire(world=2, batch=1, tokens=3, heads=2, width=4):
    return torch.arange(world * batch * tokens * heads * 3 * width, dtype=torch.float32).reshape(
        world, batch, tokens, heads, 3, width
    )


@pytest.mark.parametrize("world,batch", [(2, 1), (2, 3), (8, 1)])
def test_local_materialization_preserves_head_order_and_owns_values(world, batch):
    wire = _wire(world, batch)
    actual = packed_qkv.materialize_local_qkv(wire)
    expected = tuple(torch.cat([wire[rank, ..., slot, :] for rank in range(world)], dim=2) for slot in range(3))
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        assert result.is_contiguous()
    wire.zero_()
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("world,batch", [(2, 1), (2, 2), (8, 1)])
def test_prepared_collective_uses_send_storage_and_source_rank_sequence(monkeypatch, world, batch):
    send = _wire(world, batch)
    sent = []
    sources = torch.stack([send[0] + source * 10000 for source in range(world)])
    monkeypatch.setattr(packed_qkv.dist, "get_world_size", lambda group: world)

    def exchange(receive, wire, *, group):
        assert wire is send
        sent.append(wire.data_ptr())
        receive.copy_(sources)

    monkeypatch.setattr(packed_qkv.dist, "all_to_all_single", exchange)
    actual = packed_qkv.prepared_qkv_all_to_all(None, send)
    for slot, result in enumerate(actual):
        expected = torch.cat([sources[source, ..., slot, :] for source in range(world)], dim=1)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        assert result.is_contiguous()
    assert sent == [send.data_ptr()]


@pytest.mark.parametrize("kind", ["rank", "slot", "strided", "empty", "grad", "negative", "conjugate", "world"])
def test_invalid_wire_fails_before_collective(monkeypatch, kind):
    wire = _wire()
    if kind == "rank":
        wire = wire[0]
    elif kind == "slot":
        wire = wire[..., :2, :].contiguous()
    elif kind == "strided":
        wire = wire.transpose(2, 3)
    elif kind == "empty":
        wire = wire[:, :, :0]
    elif kind == "grad":
        wire.requires_grad_()
    elif kind == "negative":
        wire = torch._neg_view(wire)
    elif kind == "conjugate":
        wire = wire.to(torch.complex64).conj()
    monkeypatch.setattr(packed_qkv.dist, "get_world_size", lambda group: 8 if kind == "world" else 2)
    monkeypatch.setattr(packed_qkv.dist, "all_to_all_single", lambda *args, **kwargs: pytest.fail("collective"))
    with pytest.raises(ValueError):
        packed_qkv.prepared_qkv_all_to_all(None, wire)


def test_ulysses_consumes_wire_once_without_packing_projection_values(monkeypatch, mocker):
    monkeypatch.setenv("VLLM_OMNI_PACKED_QKV", "1")
    monkeypatch.setattr(ulysses, "get_ulysses_mode", lambda default: "strict")
    group = mocker.Mock(spec=SequenceParallelGroupCoordinator)
    group.ulysses_group = object()
    group.ulysses_world_size = 2
    group.ring_world_size = group.allgather_world_size = 1
    strategy = ulysses.UlyssesParallelAttention(group, 2, 1, False)
    wire = _wire()
    raw = torch.full((1, 3, 4, 4), float("nan"))
    outputs = tuple(torch.full((1, 6, 2, 4), float(slot)) for slot in range(3))

    def exchange(pg, send, use_sync):
        assert pg is group.ulysses_group and send is wire and not use_sync
        return outputs

    monkeypatch.setattr(ulysses, "prepared_qkv_all_to_all", exchange)
    monkeypatch.setattr(ulysses, "packed_qkv_all_to_all", lambda *args: pytest.fail("repacked raw projection"))
    metadata = AttentionMetadata(prepared_qkv_wire=wire)
    q, k, v, consumed, context = strategy.pre_attention(raw, raw, raw, metadata)
    assert (q is outputs[0]) and (k is outputs[1]) and (v is outputs[2])
    assert consumed.prepared_qkv_wire is None
    assert metadata.prepared_qkv_wire is wire
    assert context.use_packed_qkv


@pytest.mark.parametrize("reason", ["strategy", "joint", "gate", "mixfusion"])
def test_attention_materializes_authoritative_values_before_alternate_paths(monkeypatch, reason):
    from vllm_omni.diffusion.mixfusion.packed_attention import MIXFUSION_PLAN_KEY

    attention = object.__new__(Attention)
    nn.Module.__init__(attention)
    monkeypatch.setattr(attention, "prepared_qkv_world_size", lambda: 0 if reason == "strategy" else 2)
    wire = _wire()
    raw = torch.full((1, 3, 4, 4), float("nan"))
    metadata = AttentionMetadata(prepared_qkv_wire=wire)
    if reason == "joint":
        metadata.joint_query = torch.empty(1, 1, 4, 4)
    elif reason == "gate":
        metadata.extra["gate_compress"] = torch.empty(1)
    elif reason == "mixfusion":
        metadata.extra[MIXFUSION_PLAN_KEY] = object()
    expected = packed_qkv.materialize_local_qkv(wire)

    def forward(q, k, v, materialized):
        assert materialized.prepared_qkv_wire is None
        assert metadata.prepared_qkv_wire is wire
        for actual, reference in zip((q, k, v), expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        return q

    monkeypatch.setattr(attention, "forward", forward)
    actual = attention._forward_prepared_qkv(raw, raw, raw, metadata)
    torch.testing.assert_close(actual, expected[0], rtol=0, atol=0)


def test_attention_rejects_projection_shape_mismatch():
    attention = object.__new__(Attention)
    nn.Module.__init__(attention)
    raw = torch.empty(1, 3, 3, 4)
    with pytest.raises(ValueError, match="logical shape"):
        attention._forward_prepared_qkv(raw, raw, raw, AttentionMetadata(prepared_qkv_wire=_wire()))
