# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Numerical and execution checks against the current shared RoPE reference.

These are producer tests on one device. Rank-local SP8 inputs and every
destination's wire slot are checked; distributed transport has separate tests.
"""

from functools import cache

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope
from vllm_omni.diffusion.layers.fused_qkv_norm_rope_wire import (
    HAS_TRITON,
    fused_qkv_norm_rope_wire,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"rocm": "MI350"}, num_cards=1),
    pytest.mark.skipif(not current_omni_platform.is_rocm() or not HAS_TRITON, reason="ROCm and Triton required"),
]

_CUTS = (37746, 37747, 37748, 37749, 37750, 37751, 37753, 37755, 37757)


def _inputs(
    tokens: int,
    heads: int,
    seed: int,
    *,
    table_dtype: torch.dtype = torch.bfloat16,
    rank: int = 0,
    cut: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed + 104729 * rank)
    bf = {"device": "cuda", "dtype": torch.bfloat16}
    qkv = torch.randn(tokens, 3 * heads * 128, generator=generator, **bf)
    qw = (1 + 0.1 * torch.randn(128, device="cuda", generator=generator)).to(torch.bfloat16)
    kw = (1 + 0.1 * torch.randn(128, device="cuda", generator=generator)).to(torch.bfloat16)
    angles = torch.randn(tokens, 48, device="cuda", generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).to(table_dtype)
    if cut is not None:
        valid = max(0, min(tokens, cut - rank * tokens))
        table[valid:, :48] = 1
        table[valid:, 48:] = 0
    return qkv, qw, kw, table


@cache
def _compiled_norm():
    return torch.compile(fused_qkv_split_norm_rope, fullgraph=True)


def _reference(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    table: torch.Tensor,
    eps: float,
    world_size: int,
) -> torch.Tensor:
    """Compose independent destination slices and slots of the shared reference."""
    tokens, width = qkv.shape
    heads = width // (3 * 128)
    q, k, v, _, _ = _compiled_norm()(qkv, qw, kw, table, eps, num_heads=heads, num_kv_heads=heads, head_dim=128)
    return torch.stack(
        [
            torch.stack((qc, kc, vc), dim=-2)
            for qc, kc, vc in zip(q.chunk(world_size, 1), k.chunk(world_size, 1), v.chunk(world_size, 1), strict=True)
        ],
        dim=0,
    ).unsqueeze(1)


def _assert_wire(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Compare every BF16 word, including V and the non-rotary dimensions."""
    assert actual.shape == expected.shape
    actual_bits = actual.view(torch.int16)
    expected_bits = expected.contiguous().view(torch.int16)
    assert torch.equal(actual_bits, expected_bits), (
        f"unequal BF16 words: {(actual_bits != expected_bits).sum().item()}/{actual.numel()}; "
        f"maximum absolute error: {(actual.float() - expected.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("seed", [17, 93])
def test_wire_matches_current_compiled_reference(seed):
    args = _inputs(4720, 56, seed)
    actual = fused_qkv_norm_rope_wire(*args, 1e-5, 8)
    _assert_wire(actual, _reference(*args, 1e-5, 8))
    assert actual.is_contiguous() and actual._base is None


@pytest.mark.slow
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("cut", _CUTS)
@pytest.mark.parametrize("seed", [17, 93])
def test_sp8_full_projection_all_rank_padding_cuts(rank, cut, seed):
    args = _inputs(4720, 56, seed, rank=rank, cut=cut)
    actual = fused_qkv_norm_rope_wire(*args, 1e-5, 8)
    _assert_wire(actual, _reference(*args, 1e-5, 8))


def test_projection_and_prior_output_are_not_overwritten():
    args = _inputs(4720, 56, 1)
    original = (args[0].clone(), args[1].clone(), args[2].clone(), args[3].clone())
    prior = fused_qkv_norm_rope_wire(*args, 1e-5, 8)
    expected = prior.clone()
    for tensor in args:
        tensor.zero_()
    fresh = fused_qkv_norm_rope_wire(*args, 1e-5, 8)
    _assert_wire(prior, expected)
    assert fresh.data_ptr() != prior.data_ptr()
    _assert_wire(prior, _reference(*original, 1e-5, 8))


def test_value_payloads_are_copied_without_conversion():
    args = _inputs(4720, 56, 3)
    qkv, _, _, _ = args
    values = qkv[:, 2 * 56 * 128 :]
    encodings = torch.tensor([0, -32768, 0x7F80, -128, 0x7FC1, -62, 1, -32767], device="cuda", dtype=torch.int16)
    values.view(torch.int16).copy_(encodings.repeat(values.numel() // encodings.numel()).reshape(values.shape))
    wire = fused_qkv_norm_rope_wire(*args, 1e-5, 8)
    expected = torch.stack(values.reshape(4720, 56, 128).chunk(8, 1), dim=0).unsqueeze(1)
    assert torch.equal(wire[..., 2, :].contiguous().view(torch.int16), expected.contiguous().view(torch.int16))


def test_compiled_precision_retains_fp32_intermediates():
    """The compiled reference differs from materialized eager BF16 products."""
    args = _inputs(4720, 56, 29)
    qkv, _, _, _ = args
    qkv.fill_(1)
    actual = fused_qkv_norm_rope_wire(*args, 1e-5, 8)
    _assert_wire(actual, _reference(*args, 1e-5, 8))
    eager_q, _, _, _, _ = fused_qkv_split_norm_rope(*args, 1e-5, num_heads=56, num_kv_heads=56, head_dim=128)
    compiled_q = actual[:, 0, :, :, 0, :].permute(1, 0, 2, 3).reshape(4720, 56, 128)
    assert not torch.equal(compiled_q, eager_q)


def test_fullgraph_opaque_op_matches_reference():
    args = _inputs(4720, 56, 7)
    compiled = torch.compile(fused_qkv_norm_rope_wire, fullgraph=True)
    actual = compiled(*args, 1e-5, 8)
    _assert_wire(actual, fused_qkv_norm_rope_wire(*args, 1e-5, 8))
    _assert_wire(actual, _reference(*args, 1e-5, 8))


def test_non_default_stream_and_graph_replay():
    args = _inputs(4720, 56, 11)
    stream = torch.Stream(device="cuda")
    stream.wait_stream(torch.accelerator.current_stream())
    with stream:
        for _ in range(3):
            fused_qkv_norm_rope_wire(*args, 1e-5, 8)
    torch.accelerator.current_stream().wait_stream(stream)
    outputs: list[torch.Tensor] = []

    def run():
        outputs[:] = [fused_qkv_norm_rope_wire(*args, 1e-5, 8)]

    graph = current_omni_platform.capture_graph(run)
    assert graph is not None
    for seed in (23, 89):
        fresh = _inputs(4720, 56, seed)
        for dst, src in zip(args, fresh, strict=True):
            dst.copy_(src)
        current_omni_platform.replay_graph(graph, run)
        _assert_wire(outputs[0], _reference(*args, 1e-5, 8))
