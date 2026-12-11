# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 kernels on CUDA against their eager expressions."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.fixture(autouse=True)
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")


def _eager_swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_swiglu_matches_the_eager_expression_bit_for_bit(dtype):
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import swiglu

    generator = torch.Generator().manual_seed(0)
    for tokens in (257, 1, 4096):
        x = (torch.randn((3, tokens, 2 * 96), generator=generator) * 6).to("cuda", dtype)
        assert torch.equal(swiglu(x), _eager_swiglu(x))


def test_swiglu_matches_the_eager_expression_for_every_finite_bf16_gate():
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import swiglu

    gate = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gate = gate[gate.float().isfinite()].to("cuda")
    generator = torch.Generator().manual_seed(1)
    for _ in range(4):
        up = torch.randn(gate.shape, generator=generator).to("cuda", torch.bfloat16)
        x = torch.cat((gate[:, None], up[:, None]), dim=-1)
        actual, expected = swiglu(x), _eager_swiglu(x)
        assert torch.equal(actual.isnan(), expected.isnan())
        assert torch.equal(actual.nan_to_num(), expected.nan_to_num())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_int8_linear_does_not_depend_on_the_tile(monkeypatch, dtype, group_size):
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    generator = torch.Generator().manual_seed(0)
    m, k, n = 300, 512, 384
    x = torch.randn((m, k), generator=generator).to("cuda", dtype)
    weight = torch.randint(-64, 64, (n, k), generator=generator, dtype=torch.int8).to("cuda")
    scale = (torch.rand((n, k // group_size), generator=generator) * 0.02 + 1e-3).to("cuda")
    outputs = []
    for tile in ((16, 64, 4, 2), (64, 128, 4, 2), (64, 128, 4, 3), (128, 128, 8, 2)):
        monkeypatch.setattr(
            gemm,
            "_int8_tile",
            lambda m, n, group, device, tile=tile: (tile[0], tile[1], max(32, group), tile[2], tile[3]),
        )
        outputs.append(gemm.int8_linear(x, weight, scale))
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])
    assert outputs[0].float().abs().mean().item() > 0.05


def _fill(module: torch.nn.Module, generator: torch.Generator) -> None:
    tensors = [*module.named_parameters(), *module.named_buffers()]
    for name, tensor in tensors:
        if tensor.dtype == torch.int8:
            values = torch.randint(-64, 64, tensor.shape, generator=generator, dtype=torch.int8)
        elif name.endswith("weight_scale"):
            values = torch.rand(tensor.shape, generator=generator) * 0.02 + 1e-3
        else:
            values = torch.randn(tensor.shape, generator=generator) * 0.5
        tensor.data.copy_(values.to(tensor.dtype))


@torch.inference_mode()
@pytest.mark.parametrize("step", [1, 2])
def test_editing_block_gives_the_same_target_with_reused_source_keys_and_values(step):
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import KV, DenseBlock, EditingConditions, EditingPositions
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary, video_rotary

    generator = torch.Generator().manual_seed(0)
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads, height, width = 256, 4, 6, 8
    block = DenseBlock(hidden, heads, 512, avatar=False, last=False, quantized=True, dtype=dtype)
    block.register_buffer("x_modulation", torch.empty(3, 4, hidden, dtype=dtype), persistent=False)
    _fill(block, generator)
    block.to(device)

    def tokens(count: int, *shape: int) -> torch.Tensor:
        return torch.randn((count, *shape), generator=generator).to(device, dtype)

    head_dim = hidden // heads
    conditions = EditingConditions(
        KV(tokens(5, heads, head_dim), tokens(5, heads, head_dim)),
        KV(tokens(7, heads, head_dim), tokens(7, heads, head_dim)),
    )
    video = video_rotary([(1, height, width)], 0, head_dim, device, mode="pow")
    segment = temporal_rotary(1, 1, head_dim, device, mode="pow", dtype=dtype)
    pos = EditingPositions(video, video, segment, 0)
    target, source = tokens(height * width, hidden), tokens(height * width, hidden)

    arguments: tuple = (conditions, [], pos)
    _, _, _, source_kv = block.forward_editing(target, source, 3 - step, *arguments, cache_sink=True)
    full, _, full_kv, same_source_kv = block.forward_editing(target, source, step, *arguments, cache_sink=True)
    assert torch.equal(source_kv.key, same_source_kv.key) and torch.equal(source_kv.value, same_source_kv.value)
    reused, _, reused_kv, _ = block.forward_editing(
        target, None, step, conditions, [], pos, cache_sink=True, source_kv=source_kv
    )
    assert full.float().abs().mean().item() > 0.05
    assert torch.equal(full, reused)
    assert torch.equal(full_kv.key, reused_kv.key) and torch.equal(full_kv.value, reused_kv.value)


@torch.inference_mode()
def test_avatar_block_gives_the_same_audio_stream_with_reused_caption_keys_and_values():
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import DenseBlock
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary

    generator = torch.Generator().manual_seed(0)
    device, dtype = torch.device("cuda", 0), torch.bfloat16
    hidden, heads = 256, 4
    block = DenseBlock(hidden, heads, 512, avatar=True, last=False, quantized=True, dtype=dtype)
    block.register_buffer("x_modulation", torch.empty(3, 4, hidden, dtype=dtype), persistent=False)
    block.register_buffer("a_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
    block.register_buffer("c_modulation", torch.empty(4, hidden, dtype=dtype), persistent=False)
    _fill(block, generator)
    block.to(device)

    caption = torch.randn((9, hidden), generator=generator).to(device, dtype)
    audio = torch.randn((25, hidden), generator=generator).to(device, dtype)
    audio_rope = temporal_rotary(0, 25, hidden // heads, device, mode="pow")
    arguments: tuple = (audio, None, [], audio_rope, None, None, None, (9,))

    _, first_audio, _, first, first_raw = block.prepare_conditions(caption, *arguments)
    kept, reused_audio, _, reused, reused_raw = block.prepare_conditions(caption, *arguments, caption_kv=first.caption)
    assert kept is caption
    assert first_audio.float().abs().mean().item() > 0.05
    assert torch.equal(first_audio, reused_audio)
    for one, other in ((first.audio, reused.audio), (first.caption, reused.caption), (first_raw, reused_raw)):
        assert torch.equal(one.key, other.key) and torch.equal(one.value, other.value)
