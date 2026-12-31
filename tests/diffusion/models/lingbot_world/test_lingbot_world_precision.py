# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Official precision boundaries using CPU tensors and unchanged BF16 weights."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.diffusion.models.lingbot_world import test_lingbot_world_attention as attention_tests
from tests.diffusion.models.lingbot_world.test_lingbot_world_transformer import _cache, _tiny_model

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_fp32_linear_keeps_canonical_parameters_and_disables_outer_autocast():
    module = attention_tests._load_module()
    layer = nn.Linear(4, 3).bfloat16()
    value = torch.tensor([[1.001, -0.007, 0.313, 0.997]])
    original = {key: x.clone() for key, x in layer.state_dict().items()}
    expected = F.linear(value, layer.weight.float(), layer.bias.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = module._linear_fp32(layer, value)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, actual.bfloat16().float())
    for name, tensor in layer.state_dict().items():
        assert tensor.dtype == torch.bfloat16
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)


def test_timestep_mlp_matches_fp32_reference_with_bf16_checkpoint_values():
    module = attention_tests._load_module()
    model = _tiny_model(module, num_layers=1).bfloat16()
    original = {key: x.clone() for key, x in model.state_dict().items()}
    timesteps = torch.tensor([999.0])
    positions = timesteps.double().expand(3)
    phase = positions[:, None] * torch.pow(10000, -torch.arange(2).double() / 2)[None]
    sinusoid = torch.cat([phase.cos(), phase.sin()], -1).float()
    first, _, second = model.time_embedding
    expected = F.linear(
        F.silu(F.linear(sinusoid, first.weight.float(), first.bias.float())), second.weight.float(), second.bias.float()
    ).reshape(1, 3, model.dim)
    projection = model.time_projection[1]
    expected_projection = F.linear(F.silu(expected), projection.weight.float(), projection.bias.float())
    expected_projection = expected_projection.unflatten(-1, (6, model.dim))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual, actual_projection = model._timestep_embeddings(timesteps, batch_size=1, frames=3, dtype=torch.bfloat16)
    assert actual.dtype == actual_projection.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_projection, expected_projection, rtol=0, atol=0)
    for key, tensor in model.state_dict().items():
        assert tensor.dtype == original[key].dtype
        torch.testing.assert_close(tensor, original[key], rtol=0, atol=0)


def test_fp64_rotary_matches_official_complex_rotation_after_model_bfloat16_cast():
    module = attention_tests._load_module()
    model = _tiny_model(module, num_layers=1, attention_head_dim=128).bfloat16()
    cosine, sine = model._rotary_embedding(
        frames=3, height=2, width=3, start_frame=1077, dtype=torch.bfloat16, device=torch.device("cpu")
    )
    assert cosine.dtype == sine.dtype == torch.float64
    value = torch.randn(1, 18, 2, 128, generator=torch.Generator().manual_seed(42)).bfloat16()
    axes = torch.meshgrid(
        torch.arange(1077, 1080).double(), torch.arange(2).double(), torch.arange(3).double(), indexing="ij"
    )
    multipliers = []
    for positions, width in zip(axes, [44, 42, 42], strict=True):
        frequencies = 1 / (10000 ** (torch.arange(0, width, 2).double() / width))
        angle = positions.flatten()[:, None] * frequencies[None]
        multipliers.append(torch.polar(torch.ones_like(angle), angle))
    multiplier = torch.cat(multipliers, -1)[None, :, None]
    expected = torch.view_as_real(torch.view_as_complex(value.double().unflatten(-1, (-1, 2))) * multiplier)
    expected = expected.flatten(-2).bfloat16()
    actual = model.blocks[0].self_attn.rotary_embedding(value, cosine, sine)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ascend", [False, True])
def test_block_residual_precision_without_lease(input_dtype, ascend):
    module = attention_tests._load_module()
    model = _tiny_model(module, num_layers=1).bfloat16()
    block = model.blocks[0]
    dim = model.dim

    class SelfAttention(nn.Module):
        ulysses_world_size = 1
        norm_q = SimpleNamespace(weight=torch.ones(1, dtype=torch.bfloat16))

        def forward(self, value, **kwargs):
            assert value.dtype == torch.bfloat16
            return torch.ones_like(value)

    class CrossAttention(nn.Module):
        def forward(self, value, context, **kwargs):
            return torch.zeros_like(value, dtype=torch.bfloat16), None

    class FeedForward(nn.Module):
        def forward(self, value):
            assert value.dtype == torch.bfloat16
            return torch.zeros_like(value)

    block.self_attn = SelfAttention()
    block.cross_attn = CrossAttention()
    block.ffn = FeedForward()
    block.norm3 = nn.Identity()
    # Each increment rounds away separately in BF16, but their sum would not.
    camera_shift = 0.003 if ascend and input_dtype == torch.bfloat16 else 0.0
    block.camera_modulation = lambda value: (torch.zeros_like(value), torch.full_like(value.float(), camera_shift))
    with torch.no_grad():
        block.modulation.zero_()
    hidden = torch.ones(1, 4, dim, dtype=input_dtype)
    if ascend:
        # Exercise the eager NPU branch with CPU storage and no graph installed.
        class AscendTensor(torch.Tensor):
            @property
            def device(self):
                return SimpleNamespace(type="npu")

        hidden = hidden.as_subclass(AscendTensor)
    norm_dtypes = []
    cross_dtypes = []
    block.norm3.register_forward_pre_hook(lambda layer, inputs: cross_dtypes.append(inputs[0].dtype))
    for norm in (block.norm1, block.norm2):
        norm.register_forward_pre_hook(lambda layer, inputs: norm_dtypes.append(inputs[0].dtype))
    projection = torch.zeros(1, 1, 6, dim)
    projection[:, :, 2] = 0.001
    actual, _ = block(
        hidden,
        None,
        projection,
        torch.zeros_like(hidden),
        self_cache=None,
        cross_cache=None,
        current_start=0,
        sink_tokens=0,
        update_cache=False,
        rotary_emb=(torch.ones(4, 1), torch.zeros(4, 1)),
    )
    assert norm_dtypes == [torch.float32 if ascend else input_dtype, torch.float32]
    assert cross_dtypes == [input_dtype if ascend else torch.float32]
    if ascend and input_dtype == torch.bfloat16:
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual, hidden)
        return
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, torch.full_like(actual, 1.001), rtol=0, atol=0)
    assert not torch.equal(actual, actual.bfloat16().float())


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_head_keeps_fp32_projection_without_changing_bf16_parameters(input_dtype):
    module = attention_tests._load_module()
    head = module._LingBotHead(dim=4, out_channels=2, patch_size=(1, 1, 1), eps=1e-6).bfloat16()
    hidden = torch.tensor([[[1.001, 1.007, -0.333, 0.71], [0.1, 0.2, 0.3, 0.5]]], dtype=input_dtype)
    embedding = torch.tensor([[[0.123, -0.221, 0.357, 0.817]]])
    shift, scale = (head.modulation.unsqueeze(1).float() + embedding.unsqueeze(2)).chunk(2, dim=2)
    normalized = F.layer_norm(hidden, (4,), eps=1e-6).unflatten(1, (1, 2))
    normalized = (normalized * (1 + scale) + shift).flatten(1, 2)
    expected = F.linear(normalized, head.head.weight.float(), head.head.bias.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = head(hidden, embedding)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(parameter.dtype == torch.bfloat16 for parameter in head.parameters())


def _instrumented_head(module, *, sp_size, device_type, rank=0, gathered_tokens=None, monkeypatch):
    """A tiny model whose head and SP gather record their call order and arguments."""
    model = _tiny_model(module, num_layers=1)
    order = []
    head_calls = []
    projected_dim = model.config.out_channels * math.prod(model.config.patch_size)

    class Head(nn.Module):
        def forward(self, hidden_states, timestep_embedding, *, tokens_per_frame=None, token_offset=0):
            order.append("head")
            head_calls.append((hidden_states.shape[1], tokens_per_frame, token_offset))
            return torch.zeros(hidden_states.shape[0], hidden_states.shape[1], projected_dim)

    class Gather(nn.Module):
        def forward(self, hidden_states):
            order.append("gather")
            if gathered_tokens is None:
                return hidden_states
            return torch.zeros(hidden_states.shape[0], gathered_tokens, hidden_states.shape[2])

    model.head = Head()
    model.sp_output_gather = Gather()
    ranks = []

    def get_sp_group():
        ranks.append(rank)
        return SimpleNamespace(ulysses_rank=rank)

    monkeypatch.setattr(module, "get_sp_group", get_sp_group)
    hidden = SimpleNamespace(shape=(1, 8 // sp_size, model.dim), device=SimpleNamespace(type=device_type))
    return model, hidden, order, head_calls, ranks


def test_sp4_npu_head_runs_on_gathered_sequence_with_sp1_arguments(monkeypatch):
    module = attention_tests._load_module()
    model, hidden, order, head_calls, ranks = _instrumented_head(
        module, sp_size=4, device_type="npu", rank=2, gathered_tokens=8, monkeypatch=monkeypatch
    )

    output = model._project_head(hidden, torch.zeros(1, 2, model.dim), sp_size=4, tokens_per_frame=4, global_tokens=8)

    assert order == ["gather", "head"]
    assert head_calls == [(8, None, 0)]
    assert ranks == []
    assert output.shape == (1, 8, model.config.out_channels * math.prod(model.config.patch_size))


def test_sp4_npu_head_rejects_a_partially_gathered_sequence(monkeypatch):
    module = attention_tests._load_module()
    model, hidden, order, head_calls, _ = _instrumented_head(
        module, sp_size=4, device_type="npu", gathered_tokens=4, monkeypatch=monkeypatch
    )

    with pytest.raises(RuntimeError, match="gather the full token sequence"):
        model._project_head(hidden, torch.zeros(1, 2, model.dim), sp_size=4, tokens_per_frame=4, global_tokens=8)
    assert order == ["gather"]
    assert head_calls == []


def test_sp4_cuda_keeps_the_local_head_before_the_gather(monkeypatch):
    module = attention_tests._load_module()
    model, hidden, order, head_calls, ranks = _instrumented_head(
        module, sp_size=4, device_type="cuda", rank=3, monkeypatch=monkeypatch
    )

    model._project_head(hidden, torch.zeros(1, 2, model.dim), sp_size=4, tokens_per_frame=4, global_tokens=8)

    assert order == ["head", "gather"]
    assert head_calls == [(2, 4, 6)]
    assert ranks == [3]


def test_npu_sp1_keeps_the_unsharded_head_and_arguments(monkeypatch):
    module = attention_tests._load_module()
    model, hidden, order, head_calls, ranks = _instrumented_head(
        module, sp_size=1, device_type="npu", monkeypatch=monkeypatch
    )

    model._project_head(hidden, torch.zeros(1, 2, model.dim), sp_size=1, tokens_per_frame=4, global_tokens=8)

    assert order == ["head", "gather"]
    assert head_calls == [(8, None, 0)]
    assert ranks == []


def test_sp4_npu_forward_gathers_before_real_head_and_matches_sp1(monkeypatch):
    module = attention_tests._load_module()
    torch.manual_seed(0)
    model = _tiny_model(module, num_layers=1, num_frames_per_block=3, sliding_window_num_frames=4).eval()

    class AscendTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    class TokenWiseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = SimpleNamespace(ulysses_world_size=1)
            self.ascend = False

        def forward(self, hidden_states, context, timestep_projection, camera_hidden_states, **kwargs):
            output = hidden_states + 0.25 * camera_hidden_states
            if self.ascend:
                output = output.as_subclass(AscendTensor)
            return output, None

    block = TokenWiseBlock()
    model.blocks = nn.ModuleList([block])

    # 3 frames x 4 tokens/frame = 12 tokens; SP4 gives 3 tokens/rank so every shard boundary falls inside a frame.
    gen = torch.Generator().manual_seed(7)
    hidden_states = torch.randn(1, model.config.in_channels, 3, 4, 4, generator=gen)
    timestep = torch.tensor([[100.0, 500.0, 900.0]])
    encoder_hidden_states = torch.randn(1, 2, model.config.text_dim, generator=gen)
    camera_hidden_states = torch.randn(1, 6 * 8 * 8, 3, 4, 4, generator=gen)
    expected_projected_dim = model.config.out_channels * math.prod(model.config.patch_size)

    recorded_projected = []
    orig_unpatchify = model._unpatchify

    def capture_unpatchify(projected, **kwargs):
        recorded_projected.append(projected.clone())
        return orig_unpatchify(projected, **kwargs)

    monkeypatch.setattr(model, "_unpatchify", capture_unpatchify)

    sp1_out = model._forward(
        hidden_states,
        timestep,
        encoder_hidden_states,
        camera_hidden_states,
        cache=_cache(module, model, max_tokens=12),
        start_frame=0,
        update_cache=False,
    )
    sp1_projected = recorded_projected.pop()
    assert sp1_projected.shape == (1, 12, expected_projected_dim)
    assert not torch.equal(sp1_projected[:, :4], sp1_projected[:, 4:8])

    rank = 2
    sp_size = 4
    local_tokens = 12 // sp_size
    block.self_attn.ulysses_world_size = sp_size
    block.ascend = True
    expected_rank_shards: list[torch.Tensor] = []

    class SPPrepare(nn.Module):
        def forward(self, hidden, camera, tproj, rotary_emb, gather_sp2):
            cosine, sine = rotary_emb
            tproj_per_token = tproj.repeat_interleave(4, dim=1)
            hidden_shards = hidden.chunk(sp_size, dim=1)
            camera_shards = camera.chunk(sp_size, dim=1)
            tproj_shards = tproj_per_token.chunk(sp_size, dim=1)
            cos_shards = cosine.chunk(sp_size, dim=0)
            sin_shards = sine.chunk(sp_size, dim=0)
            expected_rank_shards[:] = [h + 0.25 * c for h, c in zip(hidden_shards, camera_shards, strict=True)]
            return (
                hidden_shards[rank],
                camera_shards[rank],
                tproj_shards[rank],
                cos_shards[rank],
                sin_shards[rank],
            )

    order = []
    head_calls = []

    class GatherBeforeHead(nn.Module):
        def forward(self, local_hidden):
            order.append("gather")
            assert local_hidden.shape == (1, local_tokens, model.dim)
            torch.testing.assert_close(
                local_hidden.as_subclass(torch.Tensor), expected_rank_shards[rank], rtol=0, atol=0
            )
            return torch.cat(expected_rank_shards, dim=1)

    real_head_forward = model.head.forward

    def tracked_head_forward(h, emb, *, tokens_per_frame=None, token_offset=0):
        order.append("head")
        head_calls.append((h.shape[1], tokens_per_frame, token_offset))
        return real_head_forward(h, emb, tokens_per_frame=tokens_per_frame, token_offset=token_offset)

    model.sp_prepare = SPPrepare()
    model.sp_output_gather = GatherBeforeHead()
    monkeypatch.setattr(model.head, "forward", tracked_head_forward)
    monkeypatch.setattr(
        module, "get_sp_group", lambda: (_ for _ in ()).throw(AssertionError("NPU SP>1 must not query ulysses_rank"))
    )

    sp4_out = model._forward(
        hidden_states,
        timestep,
        encoder_hidden_states,
        camera_hidden_states,
        cache=_cache(module, model, max_tokens=12),
        start_frame=0,
        update_cache=False,
    )
    sp4_projected = recorded_projected.pop()

    assert order == ["gather", "head"]
    assert head_calls == [(12, None, 0)]
    assert sp4_projected.shape == (1, 12, expected_projected_dim)
    torch.testing.assert_close(sp4_projected, sp1_projected, rtol=0, atol=0)
    torch.testing.assert_close(sp4_out, sp1_out, rtol=0, atol=0)


def test_postload_promotion_preserves_native_stage_rounding_including_partial_reload():
    module = attention_tests._load_module()
    model = _tiny_model(module, num_layers=1).bfloat16()
    names = [
        name
        for name, _ in model.named_parameters()
        if name.startswith(("time_embedding.", "time_projection.", "head.head."))
    ]
    parameters = dict(model.named_parameters())
    value = torch.tensor(1.001).bfloat16().float().item()
    model.load_weights((name, torch.full(parameters[name].shape, 1.001)) for name in names)
    parameters = dict(model.named_parameters())
    for name in names:
        assert parameters[name].dtype == torch.float32
        assert torch.all(parameters[name] == value)
    assert model.patch_embedding.weight.dtype == torch.bfloat16
    pointer = model.time_projection[1].weight.data_ptr()
    assert model.time_projection[1].weight.float().data_ptr() == pointer
    name = "time_projection.1.weight"
    model.load_weights([(name, torch.full(parameters[name].shape, 1.007))])
    assert torch.all(model.time_projection[1].weight == torch.tensor(1.007).bfloat16().float())
