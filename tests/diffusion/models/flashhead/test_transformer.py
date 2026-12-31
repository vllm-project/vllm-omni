# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the FlashHead checkpoint layout and independent video requests."""

import pytest
import torch

import vllm_omni.diffusion.attention.layer as attention
import vllm_omni.diffusion.models.flashhead.transformer as lite
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_CONFIG = {
    "_class_name": "WanModelAudioProject",
    "dim": 16,
    "num_heads": 2,
    "num_layers": 1,
    "ffn_dim": 24,
    "freq_dim": 8,
    "in_dim": 8,
    "out_dim": 4,
    "eps": 1e-6,
    "has_image_input": False,
    "patch_size": [1, 1, 1],
    "vae_stride": [8, 32, 32],
}


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(attention, "get_attn_backend_for_role", lambda **kwargs: (SDPABackend, None))
    monkeypatch.setattr(attention, "build_parallel_attention_strategy", lambda **kwargs: NoParallelAttention())
    monkeypatch.setattr(SDPAImpl, "forward", SDPAImpl.forward_cuda)
    monkeypatch.setattr(lite, "_AUDIO_LAYERS", 2)
    monkeypatch.setattr(lite, "_AUDIO_CHANNELS", 4)
    monkeypatch.setattr(lite, "_AUDIO_HIDDEN", 8)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7)
        yield lite.FlashHeadTransformer(_CONFIG).eval()


@torch.inference_mode()
def test_lite_rotary_positions_match_complex_multiplication():
    grid = (2, 3, 2)
    positions = torch.cartesian_prod(*(torch.arange(size) for size in grid))
    angles = []
    for coordinates, dim in zip(positions.T, (44, 42, 42), strict=True):
        scales = 10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
        angles.append(coordinates[:, None] / scales)
    angles = torch.cat(angles, dim=-1)
    rotation = torch.polar(torch.ones_like(angles), angles)
    x = torch.linspace(-1, 1, 2 * 12 * 128, dtype=torch.bfloat16).reshape(2, 12, 1, 128)
    pairs = torch.view_as_complex(x.double().reshape(2, 12, 1, 64, 2))
    expected = torch.view_as_real(pairs * rotation[:, None]).flatten(-2).to(x.dtype)
    torch.testing.assert_close(lite._rotate(x, lite._grid_rope(grid, 128, x.device)), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_spatial_partition_preserves_frame_groups_and_rotary_coordinates(model):
    patches = torch.randn(2, 16, 3, 2, 6)
    hidden, cos, sin = model.spatial_tokens(patches)
    grid = (3, 2, 6)
    expected_cos, expected_sin = lite._grid_rope(grid, 8, patches.device)
    plan = model._sp_plan["spatial_tokens"]
    ranks = [x.chunk(2, dim=plan[i].split_dim) for i, x in enumerate((hidden, cos, sin))]
    for rank, (tokens, c, s) in enumerate(zip(*ranks, strict=True)):
        torch.testing.assert_close(tokens, patches[:, :, :, rank].movedim(1, -1))
        torch.testing.assert_close(c, expected_cos.view(*grid, 1, 4)[:, rank])
        torch.testing.assert_close(s, expected_sin.view(*grid, 1, 4)[:, rank])
    torch.testing.assert_close(torch.cat(ranks[0], dim=model._sp_plan["head"].gather_dim), hidden)


@torch.inference_mode()
def test_audio_projection_uses_both_edges_of_each_eight_frame_group(model):
    audio = torch.randn(2, 17, 5, 2, 4)
    proj = model.audio_proj
    expected = [proj.proj1(audio[:, 0].flatten(1))]
    for start in (1, 9):
        frames = [audio[:, start, 0], audio[:, start, 1]]
        frames.extend(audio[:, i, 2] for i in range(start, start + 8))
        frames.extend((audio[:, start + 7, 3], audio[:, start + 7, 4]))
        expected.append(proj.proj1_vf(torch.stack(frames, dim=1).flatten(1)))
    hidden = torch.relu(torch.stack(expected, dim=1))
    tokens = proj.proj3(torch.relu(proj.proj2(hidden))).reshape(2, 3, 32, 16)
    torch.testing.assert_close(proj(audio), proj.norm(tokens))


@torch.inference_mode()
def test_batched_steps_match_independent_requests(model):
    x = torch.randn(2, 4, 3, 2, 3)
    reference = torch.randn_like(x)
    audio = torch.randn(2, 17, 5, 2, 4)
    steps = torch.tensor([1000.0, 625.0])
    first = model(x[:1], steps[:1], model.prepare_audio(audio[:1], reference[:1]), reference[:1])
    second = model(x[1:], steps[1:], model.prepare_audio(audio[1:], reference[1:]), reference[1:])
    expected = torch.cat((first, second))
    kv = model.prepare_audio(audio, reference)
    torch.testing.assert_close(model(x, steps, kv, reference), expected)
    torch.testing.assert_close(model(x, steps[:1], kv, reference), model(x, steps[:1].expand(2), kv, reference))


@torch.inference_mode()
def test_cross_attention_is_local_to_one_frame(model):
    x = torch.randn(2, 4, 3, 2, 3)
    reference = torch.randn_like(x)
    audio = torch.randn(2, 17, 5, 2, 4)
    step = torch.tensor([1000.0])
    original = model(x, step, model.prepare_audio(audio, reference), reference)
    audio[1, 9:] *= -1
    changed = model(x, step, model.prepare_audio(audio, reference), reference)
    torch.testing.assert_close(original[0], changed[0])
    torch.testing.assert_close(original[1, :, :-1], changed[1, :, :-1])
    assert not torch.allclose(original[1, :, -1], changed[1, :, -1])


def test_checkpoint_excludes_only_inactive_embeddings(model):
    weights = model.state_dict()
    weights["head.head.bias"] = torch.arange(4.0)
    extras = [("audio_emb.proj.3.bias", torch.zeros(16)), ("text_embedding.2.weight", torch.eye(16))]
    assert model.load_weights([*weights.items(), *extras]) == set(weights)
    torch.testing.assert_close(model.head.head.bias, torch.arange(4.0))
    with pytest.raises(ValueError, match="Duplicate.*head.head.bias"):
        model.load_weights([*weights.items(), ("head.head.bias", torch.zeros(4))])
    with pytest.raises(ValueError, match="Unexpected.*audio_emb.proj.5"):
        model.load_weights([("audio_emb.proj.5.weight", torch.empty(1))])
    with pytest.raises(ValueError, match="shape"):
        model.load_weights([("head.head.bias", torch.zeros(1, 4))])
    with pytest.raises(ValueError, match="floating point"):
        model.load_weights([("head.head.bias", torch.zeros(4, dtype=torch.int8))])
    del weights["audio_proj.proj1_vf.weight"]
    with pytest.raises(ValueError, match="Missing.*audio_proj.proj1_vf"):
        model.load_weights(weights.items())


def test_reject_incompatible_checkpoint_and_request_shapes(model):
    with pytest.raises(ValueError, match="Model_Lite"):
        lite.FlashHeadTransformer(dict(_CONFIG, vae_stride=[4, 8, 8]))
    x = torch.randn(2, 4, 3, 2, 3)
    audio = torch.randn(2, 17, 5, 2, 4)
    with pytest.raises(ValueError, match="17 five-frame"):
        model.prepare_audio(audio[:, :-1], x)
    kv = model.prepare_audio(audio, x)
    with pytest.raises(ValueError, match="one per request"):
        model(x, torch.zeros(3), kv, x)
    with pytest.raises(ValueError, match="matching"):
        model(x, torch.zeros(1), kv, x[:1])


@torch.inference_mode()
def test_pro_uses_four_frame_audio_windows_and_unpacks_spatial_patches(model):
    config = dict(_CONFIG, patch_size=[1, 2, 2], vae_stride=[4, 8, 8])
    pro = lite.FlashHeadTransformer(config).eval()
    x = torch.randn(2, 4, 9, 4, 6)
    audio = torch.randn(2, 33, 5, 2, 4)
    kv = pro.prepare_audio(audio, x)
    pro.head.head.weight.zero_()
    pro.head.head.bias.copy_(torch.arange(16))
    actual = pro(x, torch.tensor([1000.0]), kv, x)
    patch = torch.arange(16, dtype=x.dtype).view(2, 2, 4).permute(2, 0, 1)
    expected = patch[:, None].repeat(2, 1, 9, 2, 3)
    torch.testing.assert_close(actual, expected)
