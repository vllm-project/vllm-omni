# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from itertools import accumulate
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_A5 = pytest.param("a5", marks=hardware_marks(res={"npu": "A5"}, num_cards=1))
_ASCEND = [
    pytest.param("a2", marks=hardware_marks(res={"npu": "A2"}, num_cards=1)),
    _A5,
]
_CUDA = pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1))
# SM90 CUTLASS INT8 and SM89+ FP8 kernels have no ROCm implementation.
_NVIDIA_CUDA = pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))
_shared_devices = pytest.mark.parametrize("device", [*_ASCEND, _CUDA], indirect=True)


@pytest.fixture
def device(request: pytest.FixtureRequest) -> torch.device:
    if request.param in ("a2", "a5"):
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Requires an Ascend NPU")
        from vllm_omni.platforms.npu import is_a5

        device = torch.device("npu", 0)
        if is_a5(device) != (request.param == "a5"):
            pytest.skip(f"Requires {request.param.upper()} hardware")
        return device
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA or ROCm GPU")
    return torch.device(request.param, 0)


@pytest.mark.parametrize(("rows", "groups", "group_size"), [(17, 3, 64), (5, 9, 128), (1, 1, 128)])
@_shared_devices
def test_vidu_int8_group_scales(device: torch.device, rows: int, groups: int, group_size: int) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear

    generator = torch.Generator().manual_seed(9)
    columns = 128
    x = torch.randn(rows, groups * group_size, generator=generator, dtype=torch.bfloat16)
    weights = torch.randint(-127, 128, (columns, groups * group_size), generator=generator, dtype=torch.int8)
    scales = torch.rand(columns, groups, generator=generator) * 0.01
    grouped = x.float().view(rows, groups, group_size)
    row_scales = grouped.abs().amax(-1).clamp_min(1.0e-6) * (1.0 / 127.0)
    quantized = (grouped / row_scales[..., None]).round().clamp(-127, 127)
    dots = torch.einsum("mgk,ngk->mng", quantized, weights.view(columns, groups, group_size).float())
    expected = (dots * row_scales[:, None, :] * scales[None, :, :]).sum(-1).bfloat16()

    actual = int8_linear(x.to(device), weights.to(device), scales.to(device)).cpu()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.008)


@pytest.mark.cpu
@pytest.mark.parametrize(("rows", "columns"), [(0, 128), (3, 0)])
def test_vidu_a5_groupwise_int8_empty_output(rows: int, columns: int) -> None:
    from vllm_omni.platforms.npu.models.vidu_s3 import _a5_groupwise_int8

    groups, group_size = 3, 64
    quantized = torch.empty((rows, groups, group_size), dtype=torch.int8)
    activation_scale = torch.empty((rows, groups), dtype=torch.float32)
    weight = torch.empty((columns, groups, group_size), dtype=torch.int8)
    weight_scale = torch.empty((columns, groups), dtype=torch.float32)
    result = torch.empty((rows, columns), dtype=torch.float32)

    _a5_groupwise_int8(quantized, activation_scale, weight, weight_scale, result)

    assert result.shape == (rows, columns)


@_shared_devices
def test_vidu_attention_noncausal(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.layers import vidu_attention

    generator = torch.Generator().manual_seed(9)
    q = torch.randn((1, 4, 13, 128), generator=generator, dtype=torch.bfloat16)
    k = torch.randn((1, 4, 23, 128), generator=generator, dtype=torch.bfloat16)
    v = torch.randn(k.shape, generator=generator, dtype=k.dtype)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    actual = vidu_attention(q.to(device), k.to(device), v.to(device)).cpu()
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.02)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_int8_rounds_values_next_to_half_integer(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear

    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    x[0, :3] = torch.tensor([2.328125, 1.1640625, -1.1640625])
    weight = torch.zeros(16, 128, dtype=torch.int8)
    weight[0, :3] = torch.tensor([-126, 127, -127], dtype=torch.int8)
    scales = torch.ones(16, 1)

    output = int8_linear(x.to(device), weight.to(device), scales.to(device))
    torch.testing.assert_close(output.cpu(), torch.zeros_like(output, device="cpu"), rtol=0, atol=0)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_int8_saturates_large_finite_activations(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear

    x = torch.zeros(2, 128, dtype=torch.float32)
    large = torch.finfo(x.dtype).max * 0.999
    x[:, 0] = torch.tensor([large, -large])
    weight = torch.zeros(16, 128, dtype=torch.int8)
    weight[0, 0] = 1
    scales = torch.full((16, 1), 1.0 / 256.0)
    expected = torch.zeros(2, 16)
    expected[:, 0] = x[:, 0] * scales[0, 0]

    output = int8_linear(x.to(device), weight.to(device), scales.to(device))
    torch.testing.assert_close(output.cpu(), expected, rtol=1e-6, atol=0)


@_shared_devices
def test_vidu_rotary_tables(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, temporal_rotary, video_rotary

    generator = torch.Generator().manual_seed(9)
    data = torch.randn((6, 4, 128), generator=generator, dtype=torch.bfloat16)
    rope = temporal_rotary(4, 6, 128, device, mode="exp2", interpolation=2)
    frequency = torch.exp2(torch.arange(64).float() * (-16.0 / 128))
    angle = torch.arange(4, 10).float()[:, None, None] * frequency / 2
    left, right = data.float().chunk(2, dim=-1)
    expected = torch.cat((left * angle.cos() - right * angle.sin(), right * angle.cos() + left * angle.sin()), dim=-1)
    actual = apply_rotary(data.to(device), rope).cpu()
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0.01, rtol=0.01)

    phases = video_rotary([(1, 2, 3), (1, 2, 3)], 2, 128, device, mode="pow", pinned=True)
    assert phases.cos.shape == (12, 64)
    torch.testing.assert_close(phases.cos.cpu()[:6], phases.cos.cpu()[6:])

    phases = video_rotary([(1, 2, 2), (2, 1, 1)], 2, 128, device, mode="exp")
    positions = torch.tensor([[2, 0, 0], [2, 0, 1], [2, 1, 0], [2, 1, 1], [3, 0, 0], [4, 0, 0]])
    widths = (32, 48, 48)
    angles = torch.cat(
        [
            axis[:, None] * 256.0 ** (-2.0 * torch.arange(width // 2) / width)
            for axis, width in zip(positions.unbind(1), widths)
        ],
        dim=-1,
    )
    assert phases.widths == widths
    torch.testing.assert_close(phases.cos.cpu(), angles.cos(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(phases.sin.cpu(), angles.sin(), atol=1e-5, rtol=1e-5)


@_shared_devices
def test_vidu_fused_rotary_rounds_the_sine_term_before_fma(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases, apply_rotary

    x = torch.tensor([[[1.6328125, 0.83203125]], [[2.03125, 0.8203125]]], dtype=torch.bfloat16)
    cos = torch.tensor([[0.317528635263443], [0.9272468686103821]])
    sin = torch.tensor([[0.9482486844062805], [-0.37445056438446045]])
    partner = torch.cat((-x[..., 1:], x[..., :1]), dim=-1).float()
    sine_term = (partner * sin[:, None]).double()
    expected = (x.double() * cos[:, None].double() + sine_term).float().bfloat16()

    phases = RotaryPhases(cos.to(device), sin.to(device), (2,))
    actual = apply_rotary(x.to(device), phases, fused=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.0, atol=0.0)


@pytest.mark.cpu
def test_vidu_ascend_expert_batches_bound_padding_for_skewed_routes() -> None:
    from vllm_omni.platforms.npu.models.vidu_s3 import _expert_row_batches

    num_rows = (0, 3, 3, 3, 3, 3, 3, 2200, 0, 2000, 1800, 1600, 1200, 8192, 3, 3, 3, 3)
    offsets = list(accumulate(num_rows, initial=0))
    seen = []
    for batch, max_rows in _expert_row_batches(offsets):
        assert len(batch) <= 8
        assert len(batch) * max_rows <= max(4096, max_rows)
        assert max_rows <= 2 * min(hi - lo for _, lo, hi in batch)
        seen.extend(batch)
    assert sorted(seen) == [
        (expert, offsets[expert], offsets[expert + 1]) for expert, rows in enumerate(num_rows) if rows
    ]


def _pro_weights(columns: int, width: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    padded = (width + 127) // 128 * 128
    signed = torch.randint(-7, 8, (columns, padded), generator=generator, dtype=torch.int32)
    groups = torch.randint(1, 19, (columns, padded // 16), generator=generator, dtype=torch.uint8)
    nibbles = (signed.abs() + 8 * (signed < 0)).reshape(columns, -1, 128)
    packed = (nibbles[..., :64] + 16 * nibbles[..., 64:]).reshape(columns, -1).to(torch.uint8)
    channel = torch.rand(columns, generator=generator) * 0.02
    smooth = torch.rand(padded, generator=generator) + 0.25
    expanded = signed[:, :width] * groups.repeat_interleave(16, dim=1)[:, :width]
    return packed, groups, channel, smooth, expanded


def _pro_reference(x: torch.Tensor, weight: torch.Tensor, channel: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    values = x.float() * smooth[: x.shape[-1]]
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) * (1.0 / 127.0)
    quantized = (values / scale).round().clamp(-127, 127).int()
    return ((quantized @ weight.T).float() * scale * channel).to(x.dtype)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_pro_w4a8_unpack_preserves_signed_byte_wrapping(device: torch.device) -> None:
    from vllm_omni.platforms.npu.models.vidu_s3 import _unpack_w4a8_weights

    byte = torch.arange(256, dtype=torch.int32)
    scale = torch.arange(256, dtype=torch.int32)
    packed = byte[None, :, None].expand(256, 256, 64).to(torch.uint8).contiguous()
    group_scale = scale[:, None, None].expand(256, 256, 8).to(torch.uint8).contiguous()
    nibbles = torch.stack((byte % 16, byte // 16), dim=-1)
    signed = nibbles % 8 * (1 - 2 * (nibbles // 8))
    expected = (scale[:, None, None] * signed[None]).to(torch.int8).repeat_interleave(64, dim=-1)

    actual = _unpack_w4a8_weights(packed.to(device), group_scale.to(device), 128)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(("width", "columns"), [(128, 128), (153, 29)])
@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_pro_w4a8_linear(device: torch.device, width: int, columns: int) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import w4a8_linear

    generator = torch.Generator().manual_seed(42)
    x = torch.randn(19, width, generator=generator)
    x[0].zero_()
    packed, groups, channel, smooth, expanded = _pro_weights(columns, width, generator)
    expected = _pro_reference(x, expanded, channel, smooth)

    actual = w4a8_linear(*(value.to(device) for value in (x, packed, groups, channel, smooth)))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_pro_routed_w4a8(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch, grouped_w4a8_linear
    from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum

    generator = torch.Generator().manual_seed(17)
    x = torch.randn(9, 135, generator=generator, dtype=torch.bfloat16)
    packed, groups, channel, smooth, expanded = (
        torch.stack(parts) for parts in zip(*[_pro_weights(128, x.shape[-1], generator) for _ in range(12)])
    )
    indices = torch.tensor([[3, 1], [0, -1], [1, 0], [2**32, -1], [3, 3], [4, 5], [6, 7], [8, 8], [9, 10]])
    weights = torch.rand(indices.shape, generator=generator)
    expected = torch.zeros(x.shape[0], packed.shape[1])
    for token, experts in enumerate(indices.tolist()):
        for slot, expert in enumerate(experts):
            if 0 <= expert < len(packed):
                values = _pro_reference(x[token : token + 1], expanded[expert], channel[expert], smooth[expert])
                expected[token] += values[0].float() * weights[token, slot]

    routing = dispatch(indices.to(device), len(packed))
    assert routing.row_offsets.cpu().tolist() == [0, 5, 7, 7, 10, 11, 12, 13, 14, 16, 17, 18, 18]
    assert routing.reverse_indices[3].cpu().tolist() == [-1, -1]
    x_npu, packed_npu, groups_npu, channel_npu, smooth_npu = (
        value.to(device) for value in (x, packed, groups, channel, smooth)
    )
    routed = grouped_w4a8_linear(x_npu, packed_npu, groups_npu, channel_npu, smooth_npu, routing, gather=True)
    gathered = x_npu.index_select(0, routing.token_indices.long())
    already_routed = grouped_w4a8_linear(gathered, packed_npu, groups_npu, channel_npu, smooth_npu, routing)
    torch.testing.assert_close(already_routed.cpu(), routed.cpu(), rtol=0, atol=0)

    actual = torch.empty(expected.shape, dtype=x.dtype, device=device)
    shuffle_weighted_sum(routed, actual, routing.reverse_indices, weights.to(device))
    torch.testing.assert_close(actual.cpu(), expected.to(x.dtype), rtol=0.008, atol=0.004)


@pytest.mark.parametrize(
    ("rows", "groups", "group_size", "cols"),
    [
        (17, 4, 64, 128),
        (96, 4, 64, 128),
        (17, 3, 128, 128),
        (96, 3, 128, 128),
    ],
)
@pytest.mark.parametrize("device", [_NVIDIA_CUDA], indirect=True)
def test_vidu_sm90_int8_matches_triton_bit_for_bit(
    device: torch.device, rows: int, groups: int, group_size: int, cols: int
) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels import int8_sm90
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear

    if int8_sm90.prepare_sm90_module(device) is None:
        pytest.skip("Requires SM90 CUDA GPU with CUTLASS headers and nvcc")
    k = groups * group_size
    generator = torch.Generator().manual_seed(rows + groups + group_size)
    x = torch.randn(rows, k, generator=generator, dtype=torch.bfloat16, device="cpu").to(device)
    weight = torch.randint(-127, 128, (cols, k), generator=generator, dtype=torch.int8, device="cpu").to(device)
    weight_scale = (torch.rand(cols, groups, generator=generator, dtype=torch.float32) * 0.02 + 1e-4).to(device)

    sm90_out = int8_linear(x, weight, weight_scale, use_sm90=True)
    triton_out = int8_linear(x, weight, weight_scale, use_sm90=False)
    assert torch.equal(sm90_out.view(torch.uint16), triton_out.view(torch.uint16))


@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize("device", [_NVIDIA_CUDA], indirect=True)
def test_vidu_fp8_linear_matches_reference(device: torch.device, swiglu: bool) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.int8_sm90 import fp8_linear_supported
    from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear

    if not fp8_linear_supported(device):
        pytest.skip("Requires NVIDIA SM89+ CUDA GPU")
    k, n = 256, 128
    generator = torch.Generator().manual_seed(42 + int(swiglu))
    layer = Int8Linear(k, n, group_size=64).to(device)
    layer.weight.copy_(torch.randint(-127, 128, (n, k), generator=generator, dtype=torch.int8).to(device))
    layer.weight_scale.copy_((torch.rand(n, k // 64, generator=generator) * 0.02 + 1e-4).to(device))
    w_ref = (layer.weight.float().view(n, k // 64, 64) * layer.weight_scale.unsqueeze(-1)).view(n, k)

    x = torch.randn(32, 2 * k if swiglu else k, generator=generator, dtype=torch.bfloat16).to(device)
    if swiglu:
        gate, up = x.float().chunk(2, dim=-1)
        x_ref = torch.nn.functional.silu(gate) * up
    else:
        x_ref = x.float()
    expected = (x_ref @ w_ref.t()).to(torch.bfloat16)

    layer.enable_fp8_linear()
    actual = layer(x, swiglu=swiglu)
    rel_err = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert rel_err < 0.05


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_bf16_expert_projections(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch
    from vllm_omni.diffusion.models.vidu_s3.layers import GroupedBF16Linear

    generator = torch.Generator().manual_seed(17)
    x = torch.randn(4, 128, generator=generator, dtype=torch.bfloat16)
    weights = torch.randn(4, 128, 96, generator=generator, dtype=torch.bfloat16)
    indices = torch.tensor([[2, 0], [0, 3], [3, 2], [2, 3]])
    routing = dispatch(indices.to(device), len(weights))
    module = GroupedBF16Linear(4, 128, 96).to(device)
    with torch.no_grad():
        module.weight.copy_(weights)
        out = module(x.to(device), routing, gather=True)
        routed = x.index_select(0, routing.token_indices.cpu().long())
        torch.testing.assert_close(module(routed.to(device), routing), out, rtol=0, atol=0)
    expected = torch.stack(
        [
            row.float() @ weights[expert].float()
            for row, expert in zip(routed, routing.expert_indices.cpu(), strict=True)
        ]
    )
    torch.testing.assert_close(out.cpu(), expected.bfloat16(), rtol=0.01, atol=0.063)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
@pytest.mark.parametrize("api", ["npu_moe_init_routing_v2", "npu_moe_token_unpermute"])
def test_vidu_fused_experts_missing_routing_api(
    device: torch.device, monkeypatch: pytest.MonkeyPatch, api: str
) -> None:
    import torch_npu

    from vllm_omni.platforms.npu.models.vidu_s3 import get_fused_experts

    monkeypatch.setattr(torch_npu, api, None, raising=False)
    # Exercise the resolver without changing the process-wide cache.
    assert get_fused_experts.__wrapped__() is None


@pytest.mark.parametrize(
    ("device", "mxfp8"),
    [
        pytest.param("a2", False, marks=hardware_marks(res={"npu": "A2"}, num_cards=1)),
        pytest.param("a5", False, marks=hardware_marks(res={"npu": "A5"}, num_cards=1)),
        pytest.param("a5", True, marks=hardware_marks(res={"npu": "A5"}, num_cards=1)),
    ],
    indirect=["device"],
)
@pytest.mark.parametrize("ep_rank", [None, 0, 1, 3])
def test_vidu_fused_experts(
    device: torch.device, monkeypatch: pytest.MonkeyPatch, ep_rank: int | None, mxfp8: bool
) -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context
    from vllm_ascend import ascend_config

    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoE
    from vllm_omni.platforms.npu.models import vidu_s3
    from vllm_omni.quantization import build_quant_config

    generator = torch.Generator().manual_seed(42)
    quant = build_quant_config({"method": "mxfp8"}) if mxfp8 else None
    projections = ViduProjections(quant, device, "transformer.vidu_blocks.1.x_mlp")
    if ep_rank is None:
        model = MoE(128, 16, 480, 8, quantized=False, projections=projections)
    else:
        # Rank 3 owns only unused experts. No text EP group is initialized.
        with monkeypatch.context() as mp:
            mp.setattr(torch.distributed, "get_world_size", lambda group: 4)
            mp.setattr(torch.distributed, "get_rank", lambda group: ep_rank)
            model = MoE(128, 16, 480, 8, object(), quantized=False, parallel_mode="ep", projections=projections)
    if mxfp8:
        for layer in (model.experts.linear_fc1, model.experts.linear_fc2):
            source = (torch.randn(layer.weight.shape, generator=generator) * 0.1).bfloat16()
            layer.load_weight(layer.weight, source)
    model = model.to(device)
    x = torch.randn(17, 128, generator=generator, dtype=torch.bfloat16).to(device)
    # Irregular expert loads, multiple unused experts and non-uniform FP32 scores.
    scores = torch.rand(17, 12, generator=generator)
    weights, indices = scores.topk(8)
    weights = (weights / weights.sum(dim=1, keepdim=True)).to(device)
    indices = indices.to(device)
    outer = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    config = VllmConfig()
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", None)
    with torch.no_grad(), set_current_vllm_config(config), override_forward_context(outer):
        ascend_config.init_ascend_config(config)
        for param in model.experts.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.1)
        impl = vidu_s3.get_fused_experts()
        assert impl is not None
        fused = Mock(wraps=impl)
        monkeypatch.setattr(vidu_s3, "get_fused_experts", lambda: fused)
        actual = model.run_experts(x, weights, indices)
        assert get_forward_context() is outer
        assert model(x[:0]).shape == (0, 128)
        fused.assert_called_once()
        monkeypatch.setattr(vidu_s3, "get_fused_experts", lambda: None)
        reference = model.run_experts(x, weights, indices)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("device", [_A5], indirect=True)
def test_online_backbone_linear(device, monkeypatch, tmp_path):
    from types import SimpleNamespace

    import vllm.distributed.parallel_state as parallel_state
    from safetensors.torch import save_file
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import DenseBlock
    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.diffusion.models.vidu_s3.weights import load_weights
    from vllm_omni.quantization import build_quant_config

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    prefix = "transformer.vidu_blocks.0"
    config = build_quant_config({"method": "mxfp8", "ignored_layers": [f"{prefix}.self_attention.c_qkv"]})
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        block = DenseBlock(
            128,
            4,
            256,
            avatar=True,
            last=False,
            quantized=False,
            dtype=torch.bfloat16,
            projections=ViduProjections(config, device, prefix),
        )
    proj = block.self_attention.x_qkv
    assert proj.weight.is_meta
    weights = {key: torch.randn(value.shape, dtype=value.dtype) for key, value in block.state_dict().items()}
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    load_weights(block, path)
    assert block.self_attention.x_qkv is proj
    assert proj.weight.dtype == torch.float8_e4m3fn
    assert block.self_attention.c_qkv.weight.dtype == torch.bfloat16
    torch.testing.assert_close(block.self_attention.c_qkv.weight.cpu(), weights["self_attention.c_qkv.weight"])
    assert block.x_adamod.modulate_proj.weight.dtype == torch.bfloat16
    values = torch.randn(2, 7, 128, device=device, dtype=torch.bfloat16)
    reference = torch.nn.functional.linear(values, weights["self_attention.x_qkv.weight"].to(device))
    assert proj(values[:, :0]).shape == (2, 0, 384)
    actual = proj(values)
    assert actual.dtype == reference.dtype
    assert torch.nn.functional.cosine_similarity(actual.float().flatten(), reference.float().flatten(), dim=0) > 0.995


@pytest.mark.parametrize("device", [_A5], indirect=True)
def test_online_pro_mxfp8_experts(device, tmp_path):
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.vidu_s3.layers import GroupedBF16Linear, ViduProjections
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import GroupedMLP
    from vllm_omni.diffusion.models.vidu_s3.weights import load_weights
    from vllm_omni.quantization import build_quant_config

    prefix = "transformer.vidu_blocks.0.x_mlp.experts"
    config = build_quant_config({"method": "mxfp8", "ignored_layers": [f"{prefix}.linear_fc2"]})
    with torch.device("meta"):
        experts = GroupedMLP(3, 480, 128, quantized=False, projections=ViduProjections(config, device, prefix))
    experts.linear_fc1.tp_partition, experts.linear_fc2.tp_partition = "column", "row"
    assert experts.linear_fc1.weight.is_meta
    weights = {
        key: torch.randn((2, *value.shape), dtype=value.dtype) * 0.05 for key, value in experts.state_dict().items()
    }
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    load_weights(experts, path, tp_rank=1, tp_size=2)
    source = weights["linear_fc1.weight"][1].to(device)
    assert isinstance(experts.linear_fc2, GroupedBF16Linear)
    torch.testing.assert_close(experts.linear_fc2.weight, weights["linear_fc2.weight"][1])
    assert experts.linear_fc1.weight.dtype == torch.float8_e4m3fn
    x = torch.randn(4, 480, dtype=torch.bfloat16, device=device)
    routing = SimpleNamespace(
        token_indices=torch.tensor([3, 1, 0, 1, 2], device=device),
        row_offsets=torch.tensor([0, 2, 2, 5], device=device),
    )
    ordered = x.index_select(0, routing.token_indices)
    reference = torch.cat((ordered[:2] @ source[0], ordered[2:] @ source[2]))
    actual = experts.linear_fc1(x, routing, gather=True)
    assert torch.nn.functional.cosine_similarity(actual.float().flatten(), reference.float().flatten(), dim=0) > 0.995
    assert experts.linear_fc1(x[:0], routing).shape == (0, 128)
