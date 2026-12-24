# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""LingBot SM90 projection, partitioning and camera invariants."""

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


@pytest.mark.parametrize(("sp_size", "rank"), [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_sp2_qkv_rank_rows_preserve_each_projection_and_bias(sp_size, rank) -> None:
    module = _load_module()
    rows = torch.arange(24 * 3, dtype=torch.uint8).reshape(24, 3)
    bias = torch.arange(24, dtype=torch.bfloat16)
    for tensor in (rows, bias):
        expected = torch.cat([part.chunk(sp_size)[rank] for part in tensor.chunk(3)])
        actual = module._qkv_rank_rows(tensor, rank, sp_size)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("sp_size", [2, 4])
def test_sp2_reverse_exchange_restores_full_head_order(monkeypatch, sp_size):
    module = _load_module()
    local_tokens, heads, width = 3, 2, 4
    global_tokens = sp_size * local_tokens
    full = torch.arange(global_tokens * sp_size * heads * width).reshape(1, global_tokens, sp_size * heads, width)
    head_shards = full.chunk(sp_size, dim=2)

    for rank, (local, expected) in enumerate(zip(head_shards, full.chunk(sp_size, dim=1), strict=True)):

        def exchange(receive, send, *, group):
            assert send.is_contiguous()
            torch.testing.assert_close(send, local.reshape(sp_size, local_tokens, heads, width))
            receive.copy_(torch.cat([shard.chunk(sp_size, dim=1)[rank] for shard in head_shards]))

        monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
        actual = module._reverse_sp2(local, None, sp_size)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("sp_size", [2, 4])
def test_sp2_grouped_timestep_matches_full_token_expansion(monkeypatch, sp_size):
    module = _load_module()
    hidden = SimpleNamespace(shape=(1, 4680, 4), is_cuda=True)
    projection = torch.arange(72).reshape(1, 3, 6, 4)
    monkeypatch.setattr(module, "get_sp_group", lambda: SimpleNamespace(ulysses_world_size=sp_size))
    grouped = module._LingBotSPPrepare()(hidden, hidden, projection, (None, None), True)[2]
    expected = projection.repeat_interleave(1560, dim=1).chunk(sp_size, dim=1)
    for shard, target in zip(grouped.chunk(sp_size, dim=1), expected, strict=True):
        assert shard.shape[1] == 3
        torch.testing.assert_close(shard.repeat_interleave(1560 // sp_size, dim=1), target)


@pytest.mark.parametrize(
    ("sp_size", "tokens", "dtype", "rope_tokens", "message"),
    [
        (2, 2339, torch.bfloat16, 4680, "2340 local BF16"),
        (2, 2340, torch.float32, 4680, "2340 local BF16"),
        (2, 2340, torch.bfloat16, 2340, "global rotary tables"),
        (4, 2340, torch.bfloat16, 4680, "1170 local BF16"),
        (4, 1170, torch.bfloat16, 1170, "global rotary tables"),
    ],
)
def test_sp2_qkv_rejects_invalid_inputs_before_collectives(sp_size, tokens, dtype, rope_tokens, message) -> None:
    module = _load_module()
    attention = module.LingBotSelfAttention(dim=2, num_heads=1)
    attention.ulysses_world_size = sp_size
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


@pytest.mark.parametrize("sp_size", [2, 4])
def test_gathered_qkv_matches_full_projection_norm(monkeypatch, sp_size):
    module = _load_module()
    monkeypatch.setattr(module, "_ulysses_state", lambda: (sp_size, 0, None))
    attention = module.LingBotSelfAttention(dim=2 * sp_size, num_heads=sp_size, eps=0.5)

    qkv = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.bfloat16)
    ops = SimpleNamespace(scaled_fp8_quant=lambda x, **kwargs: (x, torch.ones(1)))
    monkeypatch.setattr("vllm._custom_ops", ops, raising=False)
    monkeypatch.setattr(module, "_gather_sp2", lambda x, group, size: x)
    monkeypatch.setattr(torch, "_scaled_mm", lambda *args, **kwargs: qkv)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda sums, group: sums.mul_(sp_size))
    attention._sp2_weight = attention._sp2_scale = attention._sp2_bias = torch.empty(0)

    rotary = (torch.ones(1, 1), torch.zeros(1, 1))
    query, key, _ = attention._gathered_qkv(torch.zeros(1, 1, 2 * sp_size), rotary)
    for actual, shard, norm in ((query, qkv[:, :2], attention.norm_q), (key, qkv[:, 2:4], attention.norm_k)):
        expected = norm(shard.repeat(1, sp_size))[:, :2]
        torch.testing.assert_close(actual.view_as(expected), expected, rtol=0, atol=0)


@pytest.mark.parametrize(("sp_size", "local_tokens"), [(2, 2340), (4, 1170)])
def test_sp2_qkv_uses_global_rotary_tables_only_for_paged_inputs(monkeypatch, sp_size, local_tokens) -> None:
    module = _load_module()
    attention = module.LingBotSelfAttention(dim=2, num_heads=1)
    attention.ulysses_world_size = sp_size
    attention._sp2_weight = torch.empty(0)
    hidden = torch.empty((1, local_tokens, 5120), dtype=torch.bfloat16, device="meta")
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
    assert calls == [((1, local_tokens, 5120), (4680, 64))]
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


def _rotary_inputs(tokens: int, heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(12116)
    value = torch.randn((1, tokens, heads, 128), generator=generator, dtype=torch.float32).bfloat16()
    steps = torch.exp(-0.1 * torch.arange(64, dtype=torch.float32))
    angle = torch.arange(tokens, dtype=torch.float32)[:, None] * steps
    return value, angle.cos(), angle.sin()


def test_sp2_rotation_matches_the_complex128_reference_bitwise() -> None:
    module = _load_module()
    value, cosine, sine = _rotary_inputs(5, 3)
    actual = module._rotate_sp2(value, cosine, sine)
    expected = module._LingBotRotaryEmbedding()(value, cosine, sine)
    assert actual.shape == value.shape
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_sp2_rotation_keeps_interleaved_pairs_and_per_token_tables() -> None:
    module = _load_module()
    value, _, _ = _rotary_inputs(4, 2)
    cosine, sine = torch.zeros(4, 64), torch.zeros(4, 64)
    cosine[::2] = 1.0
    sine[1::2] = 1.0
    even, odd = value.unflatten(-1, (-1, 2)).unbind(-1)
    pairs = module._rotate_sp2(value, cosine, sine).unflatten(-1, (-1, 2))
    assert torch.equal(pairs[:, ::2], torch.stack((even[:, ::2], odd[:, ::2]), dim=-1))
    assert torch.equal(pairs[:, 1::2], torch.stack((-odd[:, 1::2], even[:, 1::2]), dim=-1))


def test_sp2_rotation_keeps_cancellation_bits_that_fp32_loses() -> None:
    module = _load_module()
    value = torch.tensor([1.0 + 2.0**-7, 1.0], dtype=torch.bfloat16).repeat(64).view(1, 1, 1, 128)
    cosine = torch.full((1, 64), 1.0 + 2.0**-23)
    sine = torch.full((1, 64), 1.0 + 2.0**-7 + 2.0**-23)
    even, odd = value.unflatten(-1, (-1, 2)).float().unbind(-1)
    residue = torch.full((1, 1, 1, 64), 2.0**-30, dtype=torch.bfloat16)
    actual = module._rotate_sp2(value, cosine, sine)
    assert torch.equal(actual, module._LingBotRotaryEmbedding()(value, cosine, sine))
    assert torch.equal(even * cosine - odd * sine, torch.zeros(1, 1, 1, 64))
    assert torch.equal(actual.unflatten(-1, (-1, 2))[..., 0], residue)


@pytest.mark.parametrize(("sp_size", "rank"), [(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_sp2_camera_reconstructs_each_rank_bitwise(monkeypatch, sp_size, rank):
    module = attention_tests._load_module()
    attention = SimpleNamespace(ulysses_group=None, ulysses_rank=rank, ulysses_world_size=sp_size)
    frame = torch.arange(sp_size * 12, dtype=torch.bfloat16).reshape(sp_size, 3, 4)
    shards = [shard.unsqueeze(0) for shard in frame.repeat(3, 1, 1).flatten(0, 1).chunk(sp_size)]
    camera = shards[rank]

    def project(value):
        return value + 1, value - 1

    def compact_project(value):
        assert torch.equal(value, camera[:, :3])
        return project(value)

    block = SimpleNamespace(self_attn=attention, camera_modulation=compact_project)

    def gather(value, group, degree):
        assert degree == sp_size
        first = [shard[:, :3] for shard in shards]
        operands = first if value.ndim == 3 else [torch.stack(project(group)) for group in first]
        assert torch.equal(operands[rank], value)
        return torch.cat(operands)

    def consensus(value, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        assert value.item() == 1

    monkeypatch.setattr(module, "_gather_sp2", gather)
    monkeypatch.setattr(torch.distributed, "all_reduce", consensus)
    assert module._repeated_sp2_camera(camera, block.self_attn)
    actual = module._compact_sp2_camera(block, camera)
    for result, reference in zip(actual, project(camera), strict=True):
        assert result.is_contiguous()
        assert torch.equal(result.view(torch.int16), reference.view(torch.int16))


@pytest.mark.parametrize("sp_size", [2, 4])
@pytest.mark.parametrize("change", ["unequal", "signed-zero", "middle", "peer"])
def test_sp2_camera_rejects_unequal_replacements(monkeypatch, change, sp_size):
    module = attention_tests._load_module()
    attention = SimpleNamespace(ulysses_group=None, ulysses_rank=0, ulysses_world_size=sp_size)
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

    monkeypatch.setattr(module, "_gather_sp2", lambda value, group, degree: torch.cat([value] * degree))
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
