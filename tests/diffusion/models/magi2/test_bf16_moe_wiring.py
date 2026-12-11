# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_omni.diffusion.models.magi2.layers.musa.mh_moe as moe
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _moe_inputs(
    num_tokens: int,
    num_heads: int,
    *,
    hidden_size: int = 7,
    intermediate_size: int = 9,
    num_experts: int = 4,
    top_k: int = 2,
    seed: int = 419,
):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, num_heads, hidden_size, generator=generator).to(torch.bfloat16)
    shape = (num_heads * num_experts, hidden_size, intermediate_size)
    gate = (torch.randn(shape, generator=generator) * 0.3).to(torch.bfloat16)
    up = (torch.randn(shape, generator=generator) * 0.7 - 0.5).to(torch.bfloat16)
    down = torch.randn(num_heads * num_experts, intermediate_size, hidden_size, generator=generator)
    down = (down * 0.2).to(torch.bfloat16)
    # Repeat head-local IDs so different heads must use different expert banks.
    # Experts 1 and 3 have no routes, exercising empty experts and padding.
    selected = torch.tensor([0, 2]) if top_k == 2 else torch.arange(top_k)
    indices = selected.expand(num_heads, num_tokens, top_k).contiguous()
    probabilities = torch.rand(num_heads, num_tokens, top_k, generator=generator)
    probabilities = (probabilities / probabilities.sum(-1, keepdim=True)).contiguous()
    return x, probabilities, indices, gate, up, down


def _reference_forward(x, probabilities, indices, gate, up, down):
    """FP32 fused-expert math with BF16 activation and weighted-route stores."""
    num_tokens, num_heads, _ = x.shape
    experts_per_head = gate.shape[0] // num_heads
    output = torch.zeros_like(x)
    for head in range(num_heads):
        for token in range(num_tokens):
            routes = []
            for choice in range(indices.shape[-1]):
                expert = head * experts_per_head + int(indices[head, token, choice])
                gate_value = (x[token, head].float() @ gate[expert].float()).clamp(max=7)
                up_value = (x[token, head].float() @ up[expert].float()).clamp(-7, 7)
                hidden = (gate_value * torch.sigmoid(1.702 * gate_value) * (up_value + 1)).to(x.dtype)
                down_value = hidden.float() @ down[expert].float()
                routes.append((down_value * probabilities[head, token, choice]).to(x.dtype))
            output[token, head] = torch.stack(routes).sum(0)
    return output


def _assert_call_args_identity(call_args, *expected):
    assert len(call_args.args) == len(expected)
    assert all(actual is wanted for actual, wanted in zip(call_args.args, expected))


@pytest.mark.cpu
def test_reference_keeps_fp32_gate_up_until_activation():
    x = torch.ones(1, 1, 2, dtype=torch.bfloat16)
    probabilities = torch.ones(1, 1, 1)
    indices = torch.zeros(1, 1, 1, dtype=torch.long)
    weight = torch.tensor([[[1.0], [2**-8]]], dtype=torch.bfloat16)
    down = torch.ones(1, 1, 2, dtype=torch.bfloat16)
    actual = _reference_forward(x, probabilities, indices, weight, weight, down)

    projection = torch.tensor(1.0 + 2**-8)
    expected = (projection * torch.sigmoid(1.702 * projection) * (projection + 1)).to(x.dtype)
    rounded = projection.to(x.dtype).float()
    early_rounded = (rounded * torch.sigmoid(1.702 * rounded) * (rounded + 1)).to(x.dtype)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0)
    assert not torch.equal(actual, early_rounded.expand_as(actual))


def _torch_invoke(a, b, c, weights, sorted_ids, expert_ids, num_padded, *, top_k, config, fuse_swiglu):
    """Execute the launcher's route contract with Torch instead of Triton."""
    route_count = weights.numel()
    output = c.view(route_count, c.shape[-1])
    block_size = config["BLOCK_SIZE_M"]
    live_rows = int(num_padded.item())
    live_blocks = live_rows // block_size
    assert sorted_ids.numel() >= live_rows
    assert expert_ids.numel() * block_size == sorted_ids.numel()
    written = []
    for block, expert in enumerate(expert_ids[:live_blocks].tolist()):
        assert 0 <= expert < b.shape[0]
        routes = sorted_ids[block * block_size : (block + 1) * block_size].long()
        routes = routes[routes < route_count]
        written.extend(routes.tolist())
        gemm = a[routes // top_k].float() @ b[expert].float().T
        if fuse_swiglu:
            gate = gemm[:, 0::2].clamp(max=7)
            up = gemm[:, 1::2].clamp(-7, 7)
            result = gate * torch.sigmoid(1.702 * gate) * (up + 1)
        else:
            result = gemm * weights.reshape(-1)[routes, None]
        output[routes] = result.to(c.dtype)
    assert sorted(written) == list(range(route_count))


@pytest.mark.cpu
@pytest.mark.parametrize("route_ids", [[], [2, 0, 2, 0, 2], [3] * 9 + [0, 3, 0]])
def test_align_bf16_routes_preserves_routes_and_pads_expert_blocks(route_ids):
    ids = torch.tensor(route_ids, dtype=torch.int64)
    sorted_ids, expert_ids, num_padded = moe._align_bf16_routes(ids, num_experts=5, block_size=4)
    counts = torch.bincount(ids, minlength=5)
    expected_blocks = ((counts + 3) // 4).sum().item()
    assert num_padded.tolist() == [expected_blocks * 4]
    assert expert_ids.numel() >= expected_blocks
    assert sorted_ids.dtype == expert_ids.dtype == num_padded.dtype == torch.int32
    live_rows = int(num_padded.item())
    assert sorted_ids.numel() >= live_rows
    valid_ids = sorted_ids[:live_rows][sorted_ids[:live_rows] < ids.numel()].long()
    assert sorted(valid_ids.tolist()) == list(range(ids.numel()))
    for block, expert in enumerate(expert_ids[:expected_blocks].tolist()):
        block_routes = sorted_ids[block * 4 : (block + 1) * 4]
        valid = block_routes[block_routes < ids.numel()].long()
        assert torch.all(ids[valid] == expert)
        assert torch.all(block_routes[block_routes >= ids.numel()] == ids.numel())


@pytest.mark.cpu
@pytest.mark.parametrize(("num_tokens", "num_heads"), [(0, 3), (1, 1), (5, 2), (7, 3)])
def test_bf16_forward_head_offsets_and_interleaved_weights(monkeypatch, num_tokens, num_heads):
    inputs = _moe_inputs(num_tokens, num_heads)
    calls = []

    def invoke(*args, **kwargs):
        calls.append(kwargs["fuse_swiglu"])
        return _torch_invoke(*args, **kwargs)

    monkeypatch.setattr(moe, "invoke_fused_moe_bf16", invoke)
    x, probabilities, indices, gate, up, down = inputs
    actual = moe._bf16_fused_moe_forward(
        x, probabilities, indices, moe._pack_bf16_w13(gate, up), down, config=moe._BF16_MOE_CONFIG
    )
    expected = _reference_forward(*inputs)
    assert actual.shape == inputs[0].shape
    assert actual.dtype == torch.bfloat16
    if num_tokens:
        assert calls == [True, False]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu
def test_musa_bf16_forward_uses_64_wide_k_tile(monkeypatch):
    tiles = []

    def invoke(*args, **kwargs):
        tiles.append((kwargs["fuse_swiglu"], kwargs["config"]["BLOCK_SIZE_K"]))
        return _torch_invoke(*args, **kwargs)

    monkeypatch.setattr(moe, "invoke_fused_moe_bf16", invoke)
    x, probabilities, indices, gate, up, down = _moe_inputs(5, 2)
    moe._bf16_fused_moe_forward(
        x, probabilities, indices, moe._pack_bf16_w13(gate, up), down, config=moe._BF16_MOE_CONFIG
    )
    k_tile = 64
    assert tiles == [(True, k_tile), (False, k_tile)]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("device_type", "dtype", "deterministic", "num_tokens", "expected_path"),
    [
        ("musa", torch.bfloat16, "1", 1, "triton"),
        ("musa", torch.bfloat16, "0", 1, "bf16"),
        ("cpu", torch.bfloat16, None, 1, "torch"),
    ],
)
def test_local_forward_dispatch_contract(
    monkeypatch,
    device_type,
    dtype,
    deterministic,
    num_tokens,
    expected_path,
):
    config = moe.Magi2MultiHeadMoEConfig(
        hidden_size=4,
        num_heads=1,
        num_experts=2,
        top_k=1,
        expert_intermediate_size=4,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(config, ep_group=Magi2ParallelGroup(None, 1, 0))
    if device_type == "cpu":
        x_heads = torch.randn(num_tokens, 1, 4, dtype=dtype)
    else:
        # Accelerator metadata exercises dispatch without allocating on a GPU.
        x_heads = SimpleNamespace(
            device=SimpleNamespace(type=device_type),
            dtype=dtype,
            is_cuda=True,
            shape=(num_tokens, 1, 4),
        )
    probabilities = torch.tensor([[[1.0]]])
    indices = torch.tensor([[[0]]])
    route = Mock(return_value=(probabilities, indices))
    gather_ids, sorted_probs, offsets = object(), object(), object()
    sort = Mock(return_value=(gather_ids, sorted_probs, offsets))
    fast = Mock(return_value="bf16-output")
    route_buffers = object()
    torch_kernel = Mock(return_value="torch-output")
    triton_kernel = Mock(return_value="triton-output")
    monkeypatch.setattr(layer, "_route", route)
    monkeypatch.setattr(moe, "global_sort_routes", sort)
    monkeypatch.setattr(moe, "_bf16_fused_moe_forward", fast)
    monkeypatch.setattr(layer, "_get_bf16_route_buffers", Mock(return_value=route_buffers))
    monkeypatch.setattr(moe, "torch_mh_moe_forward", torch_kernel)
    monkeypatch.setattr(moe, "triton_mh_moe_forward", triton_kernel)
    if deterministic is None:
        monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)
    else:
        monkeypatch.setenv("MAGI2_DETERMINISTIC", deterministic)

    actual = layer._local_forward(x_heads)

    route.assert_called_once()
    _assert_call_args_identity(route.call_args, x_heads)
    if expected_path == "bf16":
        assert actual == "bf16-output"
        fast.assert_called_once()
        _assert_call_args_identity(
            fast.call_args,
            x_heads,
            probabilities,
            indices,
            layer._get_bf16_packed_w13(),
            layer.W_down,
            route_buffers,
        )
        assert fast.call_args.kwargs == {"config": moe._BF16_MOE_CONFIG}
        sort.assert_not_called()
        torch_kernel.assert_not_called()
        triton_kernel.assert_not_called()
    else:
        sort.assert_called_once()
        _assert_call_args_identity(sort.call_args, probabilities, indices, layer.num_experts)
        fast.assert_not_called()
        if expected_path == "torch":
            assert actual == "torch-output"
            torch_kernel.assert_called_once()
            _assert_call_args_identity(
                torch_kernel.call_args,
                x_heads,
                gather_ids,
                sorted_probs,
                offsets,
                layer.W_gate,
                layer.W_up,
                layer.W_down,
            )
            triton_kernel.assert_not_called()
        else:
            assert actual == "triton-output"
            triton_kernel.assert_called_once()
            _assert_call_args_identity(
                triton_kernel.call_args,
                x_heads,
                gather_ids,
                sorted_probs,
                offsets,
                layer.W_gate,
                layer.W_up,
                layer.W_down,
            )
            assert triton_kernel.call_args.kwargs == {
                "deterministic": deterministic == "1",
            }
            torch_kernel.assert_not_called()


@pytest.mark.cpu
def test_local_forward_fast_path_propagates_kernel_failure(monkeypatch):
    config = moe.Magi2MultiHeadMoEConfig(
        hidden_size=4,
        num_heads=1,
        num_experts=2,
        top_k=1,
        expert_intermediate_size=4,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(config, ep_group=Magi2ParallelGroup(None, 1, 0))
    x_heads = SimpleNamespace(
        device=SimpleNamespace(type="musa"),
        dtype=torch.bfloat16,
        is_cuda=True,
        # The fused route is selected for CUDA/MUSA only once the token count
        # reaches the production fast-path threshold.
        shape=(4096, 1, 4),
    )
    probabilities = torch.tensor([[[1.0]]])
    indices = torch.tensor([[[0]]])
    monkeypatch.setattr(layer, "_route", Mock(return_value=(probabilities, indices)))
    sort = Mock()
    torch_kernel = Mock()
    triton_kernel = Mock()
    error = RuntimeError("BF16 kernel failed")
    fast = Mock(side_effect=error)
    monkeypatch.setattr(moe, "global_sort_routes", sort)
    monkeypatch.setattr(moe, "_bf16_fused_moe_forward", fast)
    monkeypatch.setattr(layer, "_get_bf16_route_buffers", Mock(return_value=object()))
    monkeypatch.setattr(moe, "torch_mh_moe_forward", torch_kernel)
    monkeypatch.setattr(moe, "triton_mh_moe_forward", triton_kernel)
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)

    with pytest.raises(RuntimeError, match="BF16 kernel failed") as exc_info:
        layer._local_forward(x_heads)

    assert exc_info.value is error
    fast.assert_called_once()
    sort.assert_not_called()
    torch_kernel.assert_not_called()
    triton_kernel.assert_not_called()


@pytest.mark.cpu
def test_bf16_weight_and_route_caches_are_reused_and_invalidated():
    config = moe.Magi2MultiHeadMoEConfig(
        hidden_size=4,
        num_heads=1,
        num_experts=2,
        top_k=1,
        expert_intermediate_size=4,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(config, ep_group=Magi2ParallelGroup(None, 1, 0))
    with torch.no_grad():
        layer.W_gate.fill_(0.25)
        layer.W_up.fill_(-0.5)

    first = layer._get_bf16_packed_w13()
    assert layer._get_bf16_packed_w13() is first
    with torch.no_grad():
        layer.W_gate.add_(1)
    second = layer._get_bf16_packed_w13()
    assert second is not first
    torch.testing.assert_close(second, moe._pack_bf16_w13(layer.W_gate, layer.W_up))

    buffers = layer._get_bf16_route_buffers(8, layer.W_gate.device)
    assert layer._get_bf16_route_buffers(8, layer.W_gate.device) is buffers
    assert layer._get_bf16_route_buffers(257, layer.W_gate.device) is not buffers
