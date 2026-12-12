# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""LingBot SP2 projection, partitioning and camera invariants."""

from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.lingbot_world import test_lingbot_world_attention as attention_tests
from tests.diffusion.models.lingbot_world.test_lingbot_world_attention import (
    _allocate_single_layer,
    _load_module,
    _tokens,
)
from tests.diffusion.models.lingbot_world.test_lingbot_world_transformer import _cache, _tiny_model

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("rank", [0, 1])
def test_sp2_qkv_rank_rows_preserve_each_projection_and_bias(rank: int) -> None:
    module = _load_module()
    rows = torch.arange(24 * 3, dtype=torch.uint8).reshape(24, 3)
    bias = torch.arange(24, dtype=torch.bfloat16)
    for tensor in (rows, bias):
        expected = torch.cat([part.chunk(2)[rank] for part in tensor.chunk(3)])
        actual = module._qkv_rank_rows(tensor, rank)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("tokens", "dtype", "rope_tokens", "message"),
    [
        (2339, torch.bfloat16, 4680, "2340 local BF16"),
        (2340, torch.float32, 4680, "2340 local BF16"),
        (2340, torch.bfloat16, 2340, "global rotary tables"),
    ],
)
def test_sp2_qkv_rejects_invalid_inputs_before_collectives(tokens, dtype, rope_tokens, message) -> None:
    module = _load_module()
    attention = module.LingBotSelfAttention(dim=2, num_heads=1)
    attention._sp2_weight = torch.empty(0)
    hidden = torch.empty((1, tokens, 5120), dtype=dtype, device="meta")
    table = torch.empty((rope_tokens, 64), device="meta")
    with pytest.raises(ValueError, match=message):
        attention(
            hidden,
            cache=module.ARDiffusionPagedLayerInputs(),
            rotary_emb=(table, table),
            current_start=0,
            sink_tokens=0,
        )
    assert attention.qkv.calls == 0


def test_sp2_qkv_uses_global_rotary_tables_only_for_paged_inputs(monkeypatch) -> None:
    module = _load_module()
    attention = module.LingBotSelfAttention(dim=2, num_heads=1)
    attention._sp2_weight = torch.empty(0)
    hidden = torch.empty((1, 2340, 5120), dtype=torch.bfloat16, device="meta")
    table = torch.empty((4680, 64), device="meta")
    calls = []

    def gathered(x, rotary):
        calls.append((x.shape, rotary[0].shape))
        return (_tokens(1, 2).unsqueeze(2),) * 3

    monkeypatch.setattr(attention, "_gathered_qkv", gathered)
    module.paged_write_attn = lambda inputs, query, *args: query
    attention(
        hidden, cache=module.ARDiffusionPagedLayerInputs(), rotary_emb=(table, table), current_start=0, sink_tokens=0
    )
    assert calls == [((1, 2340, 5120), (4680, 64))]
    assert attention.qkv.calls == 0

    cache = _allocate_single_layer(module, max_tokens=8).self_attention[0]
    attention(_tokens(1, 2), cache=cache, current_start=0, sink_tokens=0)
    assert attention.qkv.calls == 1
    assert len(calls) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_sp2_paged_input_selection_follows_gathered_weights(enabled):
    module = attention_tests._load_module()
    model = _tiny_model(module, num_layers=1).eval()
    if enabled:
        model.blocks[0].self_attn._sp2_weight = torch.empty(0)
    cache = _cache(module, model)
    direct = cache.self_attention[0]
    calls = []

    def to_layer_inputs(**kwargs):
        calls.append(kwargs)
        return direct

    context = module.ARDiffusionPagedLayerContext()
    context.forward_ctx = SimpleNamespace(seq_len=4, prepare=lambda **kwargs: None)
    context.to_layer_inputs = to_layer_inputs
    cache.self_attention = [context]
    model(
        torch.randn(1, 36, 1, 4, 4),
        torch.tensor([1.0]),
        torch.randn(1, 3, 6),
        torch.randn(1, 384, 1, 4, 4),
        cache=cache,
        start_frame=0,
        update_cache=False,
    )
    assert calls == ([{"sp2_fast_path": True}] if enabled else [{}])


@pytest.mark.parametrize("rank", [0, 1])
def test_sp2_camera_reconstructs_each_rank_bitwise(monkeypatch, rank):
    module = attention_tests._load_module()
    attention = SimpleNamespace(ulysses_group=None, ulysses_rank=rank)
    halves = torch.arange(24, dtype=torch.bfloat16).reshape(2, 3, 4)
    camera = halves.repeat(3, 1, 1).flatten(0, 1).chunk(2)[rank].unsqueeze(0)
    peer = halves[1 - rank].unsqueeze(0)

    def project(value):
        return value + 1, value - 1

    def compact_project(value):
        assert torch.equal(value, camera[:, :3])
        return project(value)

    block = SimpleNamespace(self_attn=attention, camera_modulation=compact_project)

    def gather(value, group):
        other = peer if value.ndim == 3 else torch.stack(project(peer))
        return torch.cat((value, other) if rank == 0 else (other, value))

    def consensus(value, op, group):
        assert op == torch.distributed.ReduceOp.MIN

    monkeypatch.setattr(module, "_gather_sp2", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", consensus)
    assert module._repeated_sp2_camera(camera, block.self_attn)
    actual = module._compact_sp2_camera(block, camera)
    for result, reference in zip(actual, project(camera), strict=True):
        assert result.is_contiguous()
        assert torch.equal(result.view(torch.int16), reference.view(torch.int16))


@pytest.mark.parametrize("change", ["unequal", "signed-zero", "middle", "peer"])
def test_sp2_camera_rejects_unequal_replacements(monkeypatch, change):
    module = attention_tests._load_module()
    attention = SimpleNamespace(ulysses_group=None, ulysses_rank=0)
    camera = torch.zeros((1, 6, 4), dtype=torch.bfloat16)
    if change == "unequal":
        camera[0, -1, -1] = 1
    elif change == "signed-zero":
        camera[0, -1, -1] = -0.0
    elif change == "middle":
        camera[0, 2, 0] = 1

    def consensus(value, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        if change == "peer":
            assert value.item() == 1
            value.zero_()

    monkeypatch.setattr(module, "_gather_sp2", lambda value, group: torch.cat((value, torch.zeros_like(value))))
    monkeypatch.setattr(torch.distributed, "all_reduce", consensus)
    assert not module._repeated_sp2_camera(camera, attention)


def test_sp2_camera_unsupported_path_uses_original_projection(monkeypatch):
    module = attention_tests._load_module()
    model = _tiny_model(module, num_layers=1).eval()
    block = model.blocks[0]
    calls = attention_tests._record_outputs(block.cam_injector_layer1)

    def forbidden(*args, **kwargs):
        pytest.fail("Ordinary inference must not synchronize or compact the camera")

    monkeypatch.setattr(module, "_repeated_sp2_camera", forbidden)
    monkeypatch.setattr(module, "_compact_sp2_camera", forbidden)
    held = module.CameraModulationCache()
    model(
        torch.randn(1, 36, 1, 4, 4),
        torch.tensor([1.0]),
        torch.randn(1, 3, 6),
        torch.randn(1, 384, 1, 4, 4),
        cache=_cache(module, model),
        start_frame=0,
        update_cache=False,
        camera_modulation_cache=held,
    )
    assert [output.shape[1] for output in calls] == [4]
    assert set(held.entries) == {0}
