# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tile64 key pairing and zero-pad correction for the Ascend block-sparse operator, on CPU.

The operator is replaced by a stand-in that follows its documented contract:
query blocks of 64 rows, key blocks of 128 rows, no per-key mask, and the
log-sum-exp of every query row returned next to the output.
"""

import collections
import sys
import types

import pytest
import torch

from vllm_omni.diffusion.attention.ops import block_sparse
from vllm_omni.diffusion.attention.ops.npu_tile64_block_sparse import (
    npu_tile64_block_sparse_attention,
    pair_key_tiles,
    require_npu_tile64_sparse,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

SCALE = 128**-0.5


def _fake_operator(calls):
    def npu_block_sparse_attention(query, key, value, block_sparse_mask, block_shape, **kwargs):
        calls.append({"block_shape": list(block_shape), "mask_shape": tuple(block_sparse_mask.shape), **kwargs})
        q_block, k_block = block_shape
        assert k_block % 128 == 0, "the operator only accepts key blocks in multiples of 128"
        assert block_sparse_mask.dtype == torch.int8
        assert block_sparse_mask.shape[-2:] == (-(-query.shape[2] // q_block), -(-key.shape[2] // k_block))
        token_mask = block_sparse_mask.bool().repeat_interleave(q_block, dim=-2).repeat_interleave(k_block, dim=-1)
        logits = torch.matmul(query.float(), key.float().transpose(-1, -2)) * kwargs["scale_value"]
        logits = logits.masked_fill(~token_mask, float("-inf"))
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        output = torch.matmul(torch.softmax(logits, dim=-1).nan_to_num(0.0), value.float())
        return output.to(query.dtype), lse

    return npu_block_sparse_attention


@pytest.fixture
def operator_calls(monkeypatch):
    calls: list[dict] = []
    module = types.ModuleType("torch_npu")
    # mypy cannot type an attribute assigned onto a fresh ModuleType; setattr
    # is the same operation and keeps the stub idiom lint-clean.
    setattr(module, "npu_block_sparse_attention", _fake_operator(calls))
    monkeypatch.setitem(sys.modules, "torch_npu", module)
    return calls


def _tiled_inputs(sizes, heads=2, seed=0):
    """BSHD tensors padded to whole 64-token tiles, zero past each tile's valid rows."""
    generator = torch.Generator().manual_seed(seed)
    tiles = len(sizes)
    valid = torch.arange(64)[None, :] < torch.tensor(sizes)[:, None]
    tensors = []
    for _ in range(3):
        x = torch.randn(1, tiles * 64, heads, 128, generator=generator)
        tensors.append((x * valid.reshape(1, -1, 1, 1)).to(torch.bfloat16))
    return (*tensors, valid.reshape(-1))


def _reference(query, key, value, block_map, valid):
    """Exact attention over the valid keys of every selected tile and its pair partner."""
    tiles = block_map.shape[-1]
    partner = torch.arange(tiles) ^ 1
    widened = block_map.clone()
    in_range = partner < tiles
    widened[..., in_range] |= block_map[..., partner[in_range]]
    token_mask = widened.repeat_interleave(64, dim=-2).repeat_interleave(64, dim=-1) & valid[None, None, None, :]
    q, k, v = (t.float().transpose(1, 2) for t in (query, key, value))
    logits = torch.matmul(q, k.transpose(-1, -2)) * SCALE
    weights = torch.softmax(logits.masked_fill(~token_mask, float("-inf")), dim=-1).nan_to_num(0.0)
    return torch.matmul(weights, v).transpose(1, 2)


@pytest.mark.parametrize(
    "sizes",
    [[64, 64, 64, 64], [64, 17, 64, 1], [5, 64, 6, 64, 32], [64, 0, 64]],
    ids=["full_even", "ragged_even", "ragged_odd", "empty_tile_odd"],
)
def test_tile64_matches_attention_over_the_valid_keys_of_paired_tiles(operator_calls, sizes):
    query, key, value, valid = _tiled_inputs(sizes)
    tiles = len(sizes)
    generator = torch.Generator().manual_seed(1)
    block_map = torch.rand(1, 2, tiles, tiles, generator=generator) < 0.4
    block_map[..., 0] = True  # every query tile keeps at least the first key tile

    output = npu_tile64_block_sparse_attention(
        query, key, value, block_map, torch.tensor(sizes, dtype=torch.int32), SCALE
    )

    assert output.shape == query.shape and output.dtype == torch.bfloat16
    torch.testing.assert_close(output.float(), _reference(query, key, value, block_map, valid), atol=2e-2, rtol=2e-2)
    (call,) = operator_calls
    assert call["block_shape"] == [64, 128]
    assert call["mask_shape"] == (1, 2, tiles, (tiles + 1) // 2)
    assert call["q_input_layout"] == call["kv_input_layout"] == "BNSD"
    assert call["inner_precise"] == 0 and call["softmax_lse_flag"] == 1


def test_tile64_query_tile_without_a_valid_key_returns_zeros(operator_calls):
    sizes = [64, 64, 0, 0]
    query, key, value, _ = _tiled_inputs(sizes)
    block_map = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    block_map[..., 0, 0] = True  # tile 0 attends real keys
    block_map[..., 1, 2] = True  # tile 1 attends only an all-padding key block
    # tiles 2 and 3 select nothing at all

    output = npu_tile64_block_sparse_attention(
        query, key, value, block_map, torch.tensor(sizes, dtype=torch.int32), SCALE
    )

    assert torch.isfinite(output.float()).all()
    assert output[:, :64].abs().sum() > 0
    assert output[:, 64:].abs().sum() == 0


@pytest.mark.parametrize("scaled_logit", [-4.0, -12.0, -18.0, -24.0, -40.0])
def test_tile64_recovers_a_padded_block_whose_only_valid_logit_is_far_below_the_padding(operator_calls, scaled_logit):
    """One valid key beside 127 padded rows must still resolve to that key.

    Padding with zeros scores logit zero, which is unbounded above the real
    mass: ``exp(lse) = 127 + exp(-24)`` rounds to 127 in fp32, the correction
    recovers nothing, and the output collapses towards zero while staying
    finite. Padding with one of the block's own valid keys bounds the removed
    mass by ``P * M`` instead, so the correction holds at any logit.
    """
    sizes = [0, 1]  # tile 0 is entirely padding, tile 1 holds exactly one valid key
    heads, query_scale = 1, 16.0
    query, key, value = (torch.zeros(1, len(sizes) * 64, heads, 128) for _ in range(3))
    query[0, :64, 0, 0] = query_scale
    key[0, 64, 0, 0] = scaled_logit / (query_scale * SCALE)
    value[0, 64, 0] = 1.0  # the one attendable value
    query, key, value = (t.to(torch.bfloat16) for t in (query, key, value))
    block_map = torch.zeros(1, heads, len(sizes), len(sizes), dtype=torch.bool)
    block_map[0, 0, 0, 1] = True  # query tile 0 selects the tile holding that key

    output = npu_tile64_block_sparse_attention(
        query, key, value, block_map, torch.tensor(sizes, dtype=torch.int32), SCALE
    )

    # a softmax over a single key puts all its weight there, whatever the logit
    torch.testing.assert_close(output[0, :64].float(), torch.ones(64, heads, 128), atol=2e-3, rtol=2e-3)
    assert output[0, 64:].abs().sum() == 0  # the other query tile selected nothing


@pytest.mark.parametrize(
    "sizes",
    [[64, 64, 64, 64], [64, 17, 64, 1]],
    ids=["unselected_block_full", "unselected_block_padded"],
)
def test_tile64_ignores_an_unselected_block_whose_logit_is_far_above_the_selected_ones(operator_calls, sizes):
    """A key block the query did not select must not reach the correction.

    The operator's log-sum-exp covers the selected blocks only, so the
    representative logit of an unselected block is not bounded by it. One that
    sits 88 or more above overflows ``exp`` in fp32, and multiplying that
    infinity by a zero mask afterwards is NaN for the whole query row.
    """
    query, key, value, valid = _tiled_inputs(sizes)
    query, key = query.float(), key.float()
    query[..., 0] = 16.0
    key[0, 128, :, 0] = 200.0 / (16.0 * SCALE)  # the unselected block's representative row: scaled logit +200
    key[0, 128:] *= valid[128:, None, None]  # padded rows stay zero, as the caller hands them over
    query, key = query.to(torch.bfloat16), key.to(torch.bfloat16)
    block_map = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    block_map[..., 0] = True  # every query tile selects key tile 0 and nothing in the second key block

    output = npu_tile64_block_sparse_attention(
        query, key, value, block_map, torch.tensor(sizes, dtype=torch.int32), SCALE
    )

    assert torch.isfinite(output.float()).all()
    torch.testing.assert_close(output.float(), _reference(query, key, value, block_map, valid), atol=2e-2, rtol=2e-2)


def test_pair_key_tiles_folds_an_odd_tile_count_onto_whole_key_blocks():
    block_map = torch.tensor([[[[True, False, False, False, True], [False, False, True, False, False]]]])
    pair_map, pair_valid = pair_key_tiles(block_map, torch.tensor([64, 3, 0, 64, 10], dtype=torch.int32))

    assert pair_map.tolist() == [[[[True, False, True], [False, True, False]]]]
    assert pair_valid.tolist() == [67, 64, 10]


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda q, k, v, m, s: (q.float(), k.float(), v.float(), m, s), "BF16"),
        (lambda q, k, v, m, s: (q[:, :-1], k[:, :-1], v[:, :-1], m, s), "complete 64-token tiles"),
        (lambda q, k, v, m, s: (q, k, v, m[..., :1], s), "block_map"),
        (lambda q, k, v, m, s: (q, k, v, m, s[:1]), "valid-token count"),
    ],
    ids=["dtype", "partial_tile", "map_shape", "sizes_shape"],
)
def test_tile64_rejects_inputs_the_operator_cannot_take(operator_calls, mutate, match):
    query, key, value, _ = _tiled_inputs([64, 64])
    args = mutate(
        query, key, value, torch.ones(1, 2, 2, 2, dtype=torch.bool), torch.tensor([64, 64], dtype=torch.int32)
    )
    with pytest.raises(ValueError, match=match):
        npu_tile64_block_sparse_attention(*args, SCALE)
    assert not operator_calls


def test_require_reports_a_torch_npu_without_the_operator(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    with pytest.raises(ImportError, match="npu_block_sparse_attention"):
        require_npu_tile64_sparse()


def _stub_ascend_device_type(monkeypatch, reported):
    """Install a ``vllm_ascend.utils`` reporting ``reported`` as the SoC version.

    ``reported`` of ``None`` leaves the classifier out of the module, which is
    how an older vllm_ascend looks to the ``from ... import``.
    """
    device_type = type("AscendDeviceType", (), {"A2": "A2", "A3": "A3", "A5": "A5"})
    utils = types.ModuleType("vllm_ascend.utils")
    setattr(utils, "AscendDeviceType", device_type)
    if reported is not None:
        setattr(utils, "get_ascend_device_type", lambda: reported)
    parent = types.ModuleType("vllm_ascend")
    setattr(parent, "utils", utils)
    monkeypatch.setitem(sys.modules, "vllm_ascend", parent)
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", utils)
    return device_type


def test_require_refuses_a_soc_version_other_than_a3(operator_calls, monkeypatch):
    device_type = _stub_ascend_device_type(monkeypatch, "A5")
    with pytest.raises(ValueError, match="Atlas A3 only"):
        require_npu_tile64_sparse()
    assert device_type.A5 != device_type.A3


def test_require_admits_a3(operator_calls, monkeypatch):
    _stub_ascend_device_type(monkeypatch, "A3")
    require_npu_tile64_sparse()


def test_require_admits_a_device_whose_soc_version_cannot_be_read(operator_calls, monkeypatch):
    # Refusing here would make an older vllm_ascend, rather than the device,
    # the reason an A3 cannot start.
    _stub_ascend_device_type(monkeypatch, None)
    require_npu_tile64_sparse()


# torch.device("npu") needs the torch_npu backend registered, so these host-side
# tests stand in for it. The resolver memoises on its arguments and recurses to
# dispatch `auto`, so the stand-in has to be hashable.
_FakeDevice = collections.namedtuple("_FakeDevice", ("type", "index"))


def _resolve(provider="auto", precision="bf16", dtype=torch.bfloat16, head_size=128, block_size=64, device_type="npu"):
    block_sparse.resolve_block_sparse_provider.cache_clear()
    return block_sparse.resolve_block_sparse_provider(
        provider, precision, _FakeDevice(device_type, 0), dtype, head_size, block_size=block_size
    )


def test_resolver_selects_the_npu_provider_only_when_it_is_named(operator_calls):
    """Since #11859 "auto" on an Ascend part is not this route's to claim.

    That lane now carries the MindIE SD route and dense SDPA, so "auto" resolves
    the way it did before this PR and the tile64 route waits to be named, as the
    xpu, cudnn and triton providers do.
    """
    assert _resolve(provider="npu") == "npu"
    assert _resolve() == "fastvideo"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"provider": "fastvideo"}, "CUDA-only"),
        ({"provider": "triton"}, "CUDA-only"),
        ({"provider": "npu", "block_size": 128}, "64-token tiles only"),
        ({"precision": "sage"}, "BF16"),
        ({"provider": "npu", "dtype": torch.float16}, "BF16"),
        ({"provider": "npu", "head_size": 64}, "BF16"),
    ],
)
def test_resolver_refuses_what_the_npu_provider_cannot_run(operator_calls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _resolve(**kwargs)


def test_dispatch_routes_the_npu_provider(operator_calls):
    query, key, value, _ = _tiled_inputs([64, 64])
    block_map = torch.ones(1, 2, 2, 2, dtype=torch.bool)
    sizes = torch.tensor([64, 64], dtype=torch.int32)

    output = block_sparse.block_sparse_attn_bshd(query, key, value, block_map, sizes, SCALE, provider="npu")

    assert output.shape == query.shape and len(operator_calls) == 1
    with pytest.raises(ValueError, match="64-token tiles"):
        block_sparse.block_sparse_attn_bshd(query, key, value, block_map, sizes, SCALE, provider="npu", block_size=128)


@pytest.mark.parametrize("device_type", ["cpu", "cuda", "xpu"])
def test_resolver_refuses_the_npu_provider_on_a_non_ascend_device(operator_calls, device_type):
    """The operator being importable says nothing about the operand's device.

    ``require_npu_tile64_sparse`` reads the environment and takes no device, so
    with the operator present this branch admitted any device at tile64, BF16 and
    head size 128, and the caller then reached the operator with tensors it
    cannot take.
    """
    with pytest.raises(ValueError, match=f"runs on Ascend only, and this is a {device_type} device"):
        _resolve(provider="npu", device_type=device_type)
    assert not operator_calls


def test_resolver_reports_the_device_before_the_tile_on_a_non_ascend_device():
    """Order matters: the device is why this cannot run, the tile is incidental.

    With the check placed after the tile test, a non-Ascend box naming ``npu``
    with a 128-token layout is told it needs 64-token tiles, which is true of the
    operator and useless to someone whose real problem is that the operator does
    not run on their hardware at all. Pinning the order keeps the first failure
    the actionable one.
    """
    with pytest.raises(ValueError, match="runs on Ascend only, and this is a cuda device"):
        _resolve(provider="npu", device_type="cuda", block_size=128)
