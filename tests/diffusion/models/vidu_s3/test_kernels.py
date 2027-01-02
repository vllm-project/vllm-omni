# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import partial
from itertools import accumulate

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_A2 = pytest.param("a2", marks=hardware_marks(res={"npu": "A2"}, num_cards=1))
_A5 = pytest.param("a5", marks=hardware_marks(res={"npu": "A5"}, num_cards=1))
_ASCEND = [_A2, _A5]
_CUDA = pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1))
# SM90 CUTLASS INT8 and SM89+ FP8 kernels have no ROCm implementation.
_NVIDIA_CUDA = pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))
_NVIDIA_CUDA_B200 = pytest.param("cuda", marks=hardware_marks(res={"cuda": ["L4", "B200"]}, num_cards=1))
_shared_devices = pytest.mark.parametrize("device", [*_ASCEND, _CUDA], indirect=True)


@pytest.fixture
def device(request: pytest.FixtureRequest) -> torch.device:
    if request.param in ("a2", "a5"):
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Requires an Ascend NPU")
        from vllm_omni.platforms import current_omni_platform
        from vllm_omni.platforms.npu import is_a5

        device = torch.device("npu", 0)
        if is_a5(device) != (request.param == "a5"):
            pytest.skip(f"Requires {request.param.upper()} hardware")
        if request.param == "a5":
            current_omni_platform.prepare_diffusion_op_runtime("vidu_s3_pro_rope")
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
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.vidu_s3.layers import build_vidu_attention

    generator = torch.Generator().manual_seed(9)
    q = torch.randn((1, 13, 4, 128), generator=generator, dtype=torch.bfloat16)
    k = torch.randn((1, 23, 4, 128), generator=generator, dtype=torch.bfloat16)
    v = torch.randn(k.shape, generator=generator, dtype=k.dtype)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    od_config = OmniDiffusionConfig(model_class_name="ViduS3Pipeline")
    with set_current_diffusion_config(od_config):
        attention = build_vidu_attention(4, 128, role="vidu_s3.backbone")
    actual = attention(q.to(device), k.to(device), v.to(device)).cpu()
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


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
@pytest.mark.parametrize("audio", [False, True])
def test_vidu_ascend_refiner_weighted_qk_rotation(device, audio, monkeypatch):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, temporal_rotary, video_rotary
    from vllm_omni.platforms.npu.models import vidu_s3

    generator = torch.Generator().manual_seed(42)
    values = torch.randn((1, 2, 42, 128), generator=generator, dtype=torch.bfloat16).to(device)
    phases = (
        temporal_rotary(0, 42, 32, device, mode="exp")
        if audio
        else video_rotary([(2, 3, 7)], 1, 128, device, mode="exp")
    )
    weight = torch.linspace(0.5, 1.5, 128, device=device)
    expected = apply_rotary(values, phases, norm_weight=weight, intermediate_cast=False)
    norm = Mock(wraps=vidu_s3.refiner_rms_norm)
    provider = Mock(return_value=False)
    monkeypatch.setattr(vidu_s3, "refiner_rms_norm", norm)
    monkeypatch.setattr(vidu_s3, "has_ascend_triton", provider)
    actual = apply_rotary(values, phases, norm_weight=weight, intermediate_cast=False, prefer_native=True)
    norm.assert_called_once()
    assert provider.call_count == int(not audio)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.001)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
@pytest.mark.parametrize("token_major", [False, True])
def test_vidu_ascend_tiled_video_rotary_matches_reference(device, token_major, monkeypatch):
    from unittest.mock import Mock

    from vllm_omni.platforms.npu.models import vidu_s3

    if not vidu_s3.has_ascend_triton():
        pytest.skip("Requires Triton-Ascend")
    from vllm_omni.platforms.npu.models import vidu_s3_rotary

    call = Mock(wraps=vidu_s3_rotary.video_rotary_bf16)
    monkeypatch.setattr(vidu_s3_rotary, "video_rotary_bf16", call)
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, video_rotary

    generator = torch.Generator().manual_seed(42)
    x = torch.randn((1, 2, 42, 128), generator=generator, dtype=torch.bfloat16).to(device)
    if token_major:
        x = x[0].transpose(0, 1)
    else:
        x = x.float()
    phases = video_rotary([(2, 3, 7)], 1, 128, device, mode="exp")
    expected = apply_rotary(x, phases, output_dtype=torch.bfloat16)
    actual = apply_rotary(x, phases, output_dtype=torch.bfloat16, prefer_native=True)
    assert actual.is_contiguous()
    call.assert_called_once()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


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
@pytest.mark.parametrize("device", [*_ASCEND, _NVIDIA_CUDA_B200], indirect=True)
def test_vidu_pro_w4a8_linear(device: torch.device, width: int, columns: int) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import w4a8_linear

    generator = torch.Generator().manual_seed(42)
    x = torch.randn(19, width, generator=generator)
    x[0].zero_()
    packed, groups, channel, smooth, expanded = _pro_weights(columns, width, generator)
    expected = _pro_reference(x, expanded, channel, smooth)

    actual = w4a8_linear(*(value.to(device) for value in (x, packed, groups, channel, smooth)))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("width", [128, 135])
@pytest.mark.parametrize("device", [*_ASCEND, _NVIDIA_CUDA_B200], indirect=True)
def test_vidu_pro_routed_w4a8(device: torch.device, width: int) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch, grouped_w4a8_linear
    from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum

    generator = torch.Generator().manual_seed(17)
    x = torch.randn(9, width, generator=generator, dtype=torch.bfloat16)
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


def _native_g16_moe_batched(x, weight, group_scale, channel_scale, inv_smooth, routing, *, gather):
    import torch.nn.functional as F
    import torch_npu

    if gather:
        x = x.index_select(0, routing.token_indices.long())
    offsets = routing.row_offsets.cpu().tolist()
    expert_count = group_scale.shape[0]
    result = x.new_empty((x.shape[0], channel_scale.shape[-1]))
    for first in range(0, expert_count, 16):
        stop = min(first + 16, expert_count)
        start_row, stop_row = offsets[first], offsets[stop]
        if stop_row == start_row:
            continue
        active = [expert for expert in range(first, stop) if offsets[expert] < offsets[expert + 1]]
        members = torch.tensor(active, dtype=torch.int64, device=x.device)
        values = x[start_row:stop_row]
        inverse = inv_smooth.index_select(0, routing.expert_indices[start_row:stop_row].long())[:, : x.shape[-1]]
        values = (values.float() * inverse).bfloat16().contiguous()
        if values.shape[-1] != inv_smooth.shape[-1]:
            values = F.pad(values, (0, inv_smooth.shape[-1] - values.shape[-1]))
        scale = (
            (group_scale.index_select(0, members).float() * channel_scale.index_select(0, members)[..., None])
            .transpose(1, 2)
            .contiguous()
            .bfloat16()
        )
        weights = weight.index_select(0, members).contiguous()
        ends = torch.tensor([offsets[e + 1] - start_row for e in active], dtype=torch.int64, device=x.device)
        result[start_row:stop_row].copy_(
            torch_npu.npu_grouped_matmul(
                [values],
                [weights],
                antiquant_scale=[scale],
                group_list=ends,
                group_type=0,
                split_item=2,
                group_list_type=0,
                output_dtype=torch.bfloat16,
            )[0]
        )
    return result


def _native_g16_weight(packed: torch.Tensor) -> torch.Tensor:
    experts, channels, half_k = packed.shape
    padded_k = half_k * 2
    native = torch.zeros(experts, padded_k, channels // 8, dtype=torch.int32)
    shifts = 4 * torch.arange(8, dtype=torch.int64)
    for k in range(padded_k):
        block, within = divmod(k, 128)
        column = 64 * block + within % 64
        nibbles = (packed[..., column].to(torch.int32) >> (4 if within >= 64 else 0)) & 15
        signed = torch.where(nibbles < 8, nibbles, -(nibbles & 7)) & 15
        native[:, k, :] = (signed.view(experts, channels // 8, 8).to(torch.int64) << shifts).sum(-1).to(torch.int32)
    return native


@pytest.mark.parametrize("device", [_A2], indirect=True)
def test_vidu_pro_native_g16_routed(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch
    from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum
    from vllm_omni.platforms.npu.models.vidu_s3 import native_g16_moe

    generator = torch.Generator().manual_seed(23)
    width, columns, experts, tokens = 128, 96, 72, 2100
    x = torch.randn(tokens, width, generator=generator, dtype=torch.bfloat16)
    packed, groups, channel, smooth, expanded = (
        torch.stack(parts) for parts in zip(*[_pro_weights(columns, width, generator) for _ in range(experts)])
    )
    native_weight = _native_g16_weight(packed)
    used = torch.tensor([0, 1, 2, 3, 60, 61, 62, 63, 64, 65, 66, 67])
    indices = used[torch.randint(0, len(used), (tokens, 2), generator=generator)]
    indices[1, 1] = -1
    indices[3, 0] = 2**32
    indices[3, 1] = -1
    weights = torch.rand(indices.shape, generator=generator)
    expected = torch.zeros(tokens, columns)
    for token, expert_slots in enumerate(indices.tolist()):
        for slot, expert in enumerate(expert_slots):
            if 0 <= expert < experts:
                values = (x[token : token + 1].float() * smooth[expert, :width]).bfloat16().float()
                dequant = expanded[expert].float() * channel[expert][:, None]
                expected[token] += (values @ dequant.T)[0] * weights[token, slot]
    counts = [0] * experts
    for expert_slots in indices.tolist():
        for expert in expert_slots:
            counts[expert if 0 <= expert < experts else 0] += 1
    assert max(counts[4:60]) == 0 and max(counts[68:]) == 0

    for native in (True, False):
        routing = dispatch(indices.to(device), experts, native_g16=native)
        assert routing.row_offsets.cpu().tolist() == [0, *accumulate(counts)]
        assert routing.reverse_indices[3].cpu().tolist() == [-1, -1]
        routed = native_g16_moe(
            x.to(device),
            native_weight.to(device),
            groups.to(device),
            channel.to(device),
            smooth.to(device),
            routing,
            gather=True,
        )
        if native:
            batched = _native_g16_moe_batched(
                x.to(device),
                native_weight.to(device),
                groups.to(device),
                channel.to(device),
                smooth.to(device),
                routing,
                gather=True,
            )
            torch.testing.assert_close(routed.cpu(), batched.cpu(), rtol=0, atol=0)
        actual = torch.empty(expected.shape, dtype=x.dtype, device=device)
        shuffle_weighted_sum(routed, actual, routing.reverse_indices, weights.to(device), native_g16=native)
        torch.testing.assert_close(actual.cpu(), expected.to(x.dtype), rtol=0.05, atol=0.1)
        if native:
            fused = actual
        else:
            torch.testing.assert_close(fused.cpu(), actual.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_bf16_expert_projections(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import GroupedBF16Linear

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
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear, swiglu_int8_linear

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

    gate_up = torch.randn(rows, 2 * k, generator=generator, dtype=torch.bfloat16, device="cpu").to(device)
    sm90_sw = swiglu_int8_linear(gate_up, weight, weight_scale, use_sm90=True)
    triton_sw = swiglu_int8_linear(gate_up, weight, weight_scale, use_sm90=False)
    assert torch.equal(sm90_sw.view(torch.uint16), triton_sw.view(torch.uint16))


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


def _assert_mxfp8_close(actual: torch.Tensor, reference: torch.Tensor) -> None:
    actual, reference = actual.float().flatten(), reference.float().flatten()
    assert torch.nn.functional.cosine_similarity(actual, reference, dim=0) > 0.995
    rel_err = (actual - reference).norm() / reference.norm()
    assert rel_err < 0.05


@pytest.fixture(params=["ignored_layers", "prefix"])
def online_config(request):
    from vllm_omni.quantization import build_quant_config

    def build(excluded):
        if request.param == "prefix":
            component = excluded.partition(".")[0]
            return build_quant_config({component: {"method": "mxfp8"}, excluded: None})
        return build_quant_config({"method": "mxfp8", "ignored_layers": [excluded]})

    return build


@pytest.mark.parametrize("device", [_A5], indirect=True)
def test_online_backbone_linear(device, monkeypatch, tmp_path, online_config):
    from types import SimpleNamespace

    import vllm.distributed.parallel_state as parallel_state
    from safetensors.torch import save_file
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import DenseBlock
    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    prefix = "transformer.vidu_blocks.0"
    config = online_config(f"{prefix}.self_attention.c_qkv")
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
    generator = torch.Generator().manual_seed(42)
    weights = {
        key: torch.randn(value.shape, dtype=value.dtype, generator=generator)
        for key, value in block.state_dict().items()
    }
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    load_weights(block, path)
    assert block.self_attention.x_qkv is proj
    assert proj.weight.dtype == torch.float8_e4m3fn
    assert block.self_attention.c_qkv.weight.dtype == torch.bfloat16
    torch.testing.assert_close(block.self_attention.c_qkv.weight.cpu(), weights["self_attention.c_qkv.weight"])
    assert block.x_adamod.modulate_proj.weight.dtype == torch.bfloat16
    values = torch.randn(2, 7, 128, generator=generator, dtype=torch.bfloat16).to(device)
    reference = torch.nn.functional.linear(values, weights["self_attention.x_qkv.weight"].to(device))
    assert proj(values[:, :0]).shape == (2, 0, 384)
    actual = proj(values)
    assert actual.dtype == reference.dtype
    _assert_mxfp8_close(actual, reference)


@pytest.mark.parametrize("device", [_A5], indirect=True)
def test_online_refiner_converts_groupwise_weights(device, monkeypatch, online_config):
    from types import SimpleNamespace

    import vllm.distributed.parallel_state as parallel_state
    from vllm.config import VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import ViduS3DenseRefiner
    from vllm_omni.diffusion.models.vidu_s3.layers import GatedMLP, ViduProjections

    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    refiner = ViduS3DenseRefiner.__new__(ViduS3DenseRefiner)
    torch.nn.Module.__init__(refiner)
    refiner.mlp = GatedMLP(256, 256, quantized=True)
    refiner.embed = torch.nn.Linear(16, 32)
    embed = refiner.embed
    config = online_config("refiner.mlp.linear_fc2")
    generator = torch.Generator().manual_seed(42)
    expected = []
    for layer, size in [(refiner.mlp.linear_fc1, 128), (refiner.mlp.linear_fc2, 64)]:
        layer.weight.random_(-127, 128, generator=generator)
        layer.weight_scale.uniform_(0.001, 0.02, generator=generator)
        expected.append((layer.weight * layer.weight_scale.repeat_interleave(size, dim=1)).bfloat16())
    with set_current_vllm_config(VllmConfig()):
        refiner._convert_int8_projections(ViduProjections(config, device, "refiner"))
    assert refiner.embed is embed
    fc1, fc2 = refiner.mlp.linear_fc1, refiner.mlp.linear_fc2
    assert fc1.weight.dtype == torch.float8_e4m3fn
    assert fc1.weight.shape == (256, 512)
    assert fc1.weight_scale.shape == (4, 512, 2)
    torch.testing.assert_close(fc2.weight.cpu(), expected[1])
    x = torch.randn(2, 5, 256, generator=generator, dtype=torch.bfloat16).to(device)
    assert fc1(x[:, :0]).shape == (2, 0, 512)
    result = fc1(x)
    reference = torch.nn.functional.linear(x, expected[0].to(device))
    _assert_mxfp8_close(result, reference)


@pytest.mark.parametrize("device", [_A5], indirect=True)
def test_online_pro_mxfp8_experts(device, tmp_path, online_config):
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import GroupedBF16Linear, GroupedMLP
    from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

    prefix = "transformer.vidu_blocks.0.x_mlp.experts"
    config = online_config(f"{prefix}.linear_fc2")
    with torch.device("meta"):
        experts = GroupedMLP(3, 480, 128, quantized=False, projections=ViduProjections(config, device, prefix))
    experts.linear_fc1.tp_partition, experts.linear_fc2.tp_partition = "column", "row"
    assert experts.linear_fc1.weight.is_meta
    generator = torch.Generator().manual_seed(42)
    weights = {
        key: torch.randn((2, *value.shape), dtype=value.dtype, generator=generator) * 0.05
        for key, value in experts.state_dict().items()
    }
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    load_weights(experts, path, tp_rank=1, tp_size=2)
    source = weights["linear_fc1.weight"][1].to(device)
    assert isinstance(experts.linear_fc2, GroupedBF16Linear)
    torch.testing.assert_close(experts.linear_fc2.weight, weights["linear_fc2.weight"][1])
    assert experts.linear_fc1.weight.dtype == torch.float8_e4m3fn
    x = torch.randn(4, 480, generator=generator, dtype=torch.bfloat16).to(device)
    routing = SimpleNamespace(
        token_indices=torch.tensor([3, 1, 0, 1, 2], device=device),
        row_offsets=torch.tensor([0, 2, 2, 5], device=device),
    )
    ordered = x.index_select(0, routing.token_indices)
    reference = torch.cat((ordered[:2] @ source[0], ordered[2:] @ source[2]))
    actual = experts.linear_fc1(x, routing, gather=True)
    _assert_mxfp8_close(actual, reference)
    assert experts.linear_fc1(x[:0], routing).shape == (0, 128)


def _torch_rotary_reference(
    x: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    widths: tuple[int, ...],
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = output_dtype or x.dtype
    cos = cosine[:, None, :] if x.ndim == 3 else cosine
    sin = sine[:, None, :] if x.ndim == 3 else sine
    parts: list[torch.Tensor] = []
    offset = 0
    for width in widths:
        half = width // 2
        left, right = x[..., offset : offset + width].float().split(half, dim=-1)
        c = cos[..., offset // 2 : offset // 2 + half].float()
        s = sin[..., offset // 2 : offset // 2 + half].float()
        if low_precision:
            c_left, s_right = (left * c).to(x.dtype), (right * s).to(x.dtype)
            c_right, s_left = (right * c).to(x.dtype), (left * s).to(x.dtype)
            parts.extend(
                ((c_left.float() - s_right.float()).to(x.dtype), (c_right.float() + s_left.float()).to(x.dtype))
            )
        elif fused:
            s_neg = (-right * s).double()
            s_pos = (left * s).double()
            parts.extend(
                (
                    (left.double() * c.double() + s_neg).float(),
                    (right.double() * c.double() + s_pos).float(),
                )
            )
        else:
            parts.extend((left * c - right * s, right * c + left * s))
        offset += width
    if offset < x.shape[-1]:
        parts.append(x[..., offset:].float())
    return torch.cat([part.to(target_dtype) for part in parts], dim=-1)


@_shared_devices
def test_vidu_fused_norm_rotary_variants(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, temporal_rotary, video_rotary
    from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm as DenseRMSNorm
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import RMSNorm as MoERMSNorm

    generator = torch.Generator().manual_seed(11)
    q = torch.randn((32, 4, 3, 128), generator=generator, dtype=torch.bfloat16).to(device).unbind(-2)[0]
    dense_norm = DenseRMSNorm(128, dtype=torch.bfloat16).to(device)
    dense_norm.weight.data.copy_(torch.randn(128, generator=generator, dtype=torch.bfloat16).to(device))
    moe_norm = MoERMSNorm(128).to(device)
    moe_norm.weight.data.copy_(dense_norm.weight.data)
    rope = video_rotary(((2, 4, 4),), 0, 128, device, mode="exp")

    actual_dense = apply_rotary(q, rope, norm_weight=dense_norm.weight, apply_norm=True)
    expected_dense = _torch_rotary_reference(dense_norm(q).cpu(), rope.cos.cpu(), rope.sin.cpu(), rope.widths)
    torch.testing.assert_close(actual_dense.cpu(), expected_dense, rtol=1.6e-2, atol=1.6e-2)

    bias = torch.randn(128, generator=generator, dtype=torch.bfloat16).to(device)
    out_buf = torch.empty_like(q)
    written_bias = apply_rotary(q, rope, norm_weight=dense_norm.weight, apply_norm=True, add_bias=bias, out=out_buf)
    assert written_bias is out_buf
    torch.testing.assert_close(out_buf.cpu(), expected_dense + bias.cpu(), rtol=1.6e-2, atol=1.6e-2)
    inplace_q = q.contiguous()
    written_inplace = apply_rotary(
        inplace_q, rope, norm_weight=dense_norm.weight, apply_norm=True, add_bias=bias, out=inplace_q
    )
    assert written_inplace is inplace_q
    torch.testing.assert_close(inplace_q.cpu(), out_buf.cpu(), rtol=0.0, atol=0.0)

    actual_refiner = apply_rotary(
        q,
        rope,
        norm_weight=dense_norm.weight,
        apply_norm=True,
        intermediate_cast=False,
        output_dtype=q.dtype,
    )
    expected_refiner = _torch_rotary_reference(
        dense_norm(q.float()).cpu(),
        rope.cos.cpu(),
        rope.sin.cpu(),
        rope.widths,
        output_dtype=q.dtype,
    )
    torch.testing.assert_close(actual_refiner.cpu(), expected_refiner, rtol=1.6e-2, atol=1.6e-2)

    actual_moe = apply_rotary(
        q,
        rope,
        norm_weight=moe_norm.weight,
        apply_norm=True,
        norm_bf16_gain=True,
        fused=True,
    )
    expected_moe = _torch_rotary_reference(
        moe_norm(q).cpu(),
        rope.cos.cpu(),
        rope.sin.cpu(),
        rope.widths,
        fused=True,
    )
    torch.testing.assert_close(actual_moe.cpu(), expected_moe, rtol=1.6e-2, atol=1.6e-2)

    seg = temporal_rotary(1, 1, 128, device, mode="pow", dtype=torch.bfloat16)
    actual_lp = apply_rotary(q, seg, apply_norm=False, intermediate_cast=False, low_precision=True)
    expected_lp = _torch_rotary_reference(q.cpu(), seg.cos.cpu(), seg.sin.cpu(), seg.widths, low_precision=True)
    torch.testing.assert_close(actual_lp.cpu(), expected_lp, rtol=0.0, atol=0.0)

    wide = torch.randn((8, 2, 384), generator=generator, dtype=torch.bfloat16).to(device)
    wide_norm = DenseRMSNorm(384, dtype=torch.bfloat16).to(device)
    wide_norm.weight.data.copy_(torch.randn(384, generator=generator, dtype=torch.bfloat16).to(device))
    wide_rope = temporal_rotary(0, 8, 128, device, mode="exp")
    actual_wide = apply_rotary(
        wide,
        wide_rope,
        norm_weight=wide_norm.weight,
        apply_norm=True,
        output_dtype=torch.float32,
    )
    expected_wide = _torch_rotary_reference(
        wide_norm(wide).cpu(),
        wide_rope.cos.cpu(),
        wide_rope.sin.cpu(),
        wide_rope.widths,
        output_dtype=torch.float32,
    )
    torch.testing.assert_close(actual_wide.cpu(), expected_wide, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("rows", "groups", "group_size"), [(17, 3, 64), (5, 4, 128)])
@pytest.mark.parametrize("device", [_CUDA], indirect=True)
def test_vidu_swiglu_int8_linear(device: torch.device, rows: int, groups: int, group_size: int) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear, swiglu_int8_linear

    generator = torch.Generator().manual_seed(13)
    k = groups * group_size
    columns = 128
    gate_up = torch.randn((rows, 2 * k), generator=generator, dtype=torch.bfloat16).to(device)
    weights = torch.randint(-127, 128, (columns, k), generator=generator, dtype=torch.int8).to(device)
    scales = (torch.rand((columns, groups), generator=generator) * 0.01 + 1e-4).to(device)

    gate, up = gate_up.chunk(2, dim=-1)
    hidden = (torch.nn.functional.silu(gate.float()) * up.float()).to(gate_up.dtype)
    expected = int8_linear(hidden, weights, scales)
    actual = swiglu_int8_linear(gate_up, weights, scales, output_dtype=gate_up.dtype)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0.02, rtol=0.008)


@_shared_devices
def test_vidu_gated_mlp_int8(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear
    from vllm_omni.diffusion.models.vidu_s3.layers import GatedMLP

    generator = torch.Generator().manual_seed(17)
    mlp = GatedMLP(128, 128, quantized=True)
    for linear in (mlp.linear_fc1, mlp.linear_fc2):
        linear.weight.copy_(torch.randint(-127, 128, linear.weight.shape, generator=generator, dtype=torch.int8))
        linear.weight_scale.copy_(torch.rand(linear.weight_scale.shape, generator=generator) * 0.01 + 1e-4)
    mlp = mlp.to(device)
    x = torch.randn((11, 128), generator=generator, dtype=torch.bfloat16).to(device)
    projected = int8_linear(x, mlp.linear_fc1.weight, mlp.linear_fc1.weight_scale)
    gate, up = projected.chunk(2, dim=-1)
    hidden = (torch.nn.functional.silu(gate.float()) * up.float()).to(x.dtype)
    expected = int8_linear(hidden, mlp.linear_fc2.weight, mlp.linear_fc2.weight_scale).cpu()
    actual = mlp(x).cpu()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.008)


@_shared_devices
def test_vidu_refiner_affine(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import refiner_affine

    generator = torch.Generator().manual_seed(19)
    x = torch.randn((32, 1, 256), generator=generator, dtype=torch.bfloat16).to(device)
    residual = torch.randn((32, 1, 256), generator=generator, dtype=torch.bfloat16).to(device)
    scale = torch.randn((2, 1, 256), generator=generator, dtype=torch.float32).to(device)
    selector = (torch.arange(32, device=device) >= 8).long()

    vals = x.float()
    normed = vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + 1e-6)
    actual_sel = refiner_affine(x, scale, residual, selector=selector)
    expected_sel = residual + (normed * scale[selector]).to(x.dtype)
    torch.testing.assert_close(actual_sel.cpu(), expected_sel.cpu(), rtol=1.6e-2, atol=1.6e-2)

    actual_nosel = refiner_affine(x, scale[1], None)
    expected_nosel = (normed * scale[1]).to(x.dtype)
    torch.testing.assert_close(actual_nosel.cpu(), expected_nosel.cpu(), rtol=1.6e-2, atol=1.6e-2)

    residual_fp32 = residual.float()
    actual_promoted = refiner_affine(x, scale, residual_fp32, selector=selector)
    expected_promoted = residual_fp32 + (normed * scale[selector]).to(x.dtype)
    assert actual_promoted.dtype == torch.float32
    tol = 1.6e-2 if device.type == "npu" else 0.0
    torch.testing.assert_close(actual_promoted.cpu(), expected_promoted.cpu(), rtol=tol, atol=tol)


@pytest.mark.parametrize("device", [_CUDA], indirect=True)
def test_vidu_dac_audio_vae_staging_roundtrip(device: torch.device, tmp_path) -> None:
    import gc
    import json

    from safetensors.torch import save_file

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.vidu_s3.conditioning import DacAudioVAE, DACEncoderWrapper
    from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline

    model_root = tmp_path / "vidu"
    audio_dir = model_root / "audio_vae"
    audio_dir.mkdir(parents=True)
    (model_root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "ViduS3Pipeline",
                "models": {"avatar-mini": {"task": "avatar", "variant": "mini", "subfolder": "avatar-mini"}},
            }
        )
    )
    enc_cfg = {"in_channels": 2, "latent_dim": 128, "d_model": 16, "strides": [4, 5, 6, 8]}
    (audio_dir / "config.json").write_text(
        json.dumps(
            {
                "sample_rate": 48000,
                "downsampling_ratio": 960,
                "io_channels": 2,
                "latent_dim": 64,
                "norm_latents": False,
                "encoder": enc_cfg,
            }
        )
    )
    wrapper = DACEncoderWrapper(**enc_cfg)
    save_file(
        {f"encoder.{k}": v.contiguous() for k, v in wrapper.state_dict().items()}, str(audio_dir / "model.safetensors")
    )

    od_config = OmniDiffusionConfig(
        model=str(model_root),
        model_class_name="ViduS3Pipeline",
        task_type="avatar",
        dtype=torch.bfloat16,
        enforce_eager=True,
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
        model_config={"model_variant": "avatar-mini", "text_encoder_device": "cpu"},
    )
    pipeline = ViduS3Pipeline(od_config=od_config)
    pipeline.device = device
    pipeline.audio_vae = DacAudioVAE(str(audio_dir), device="cpu")
    pipeline.speech_encoder = lambda wave: torch.zeros((1, 33, 768), device=device, dtype=torch.float32)

    resident_vae = DacAudioVAE(str(audio_dir), device=device)
    resident_pipeline = ViduS3Pipeline(od_config=od_config)
    resident_pipeline.device = device
    resident_pipeline.audio_vae = resident_vae
    resident_pipeline.speech_encoder = pipeline.speech_encoder

    waveform = torch.randn((1, 2, 24_000), generator=torch.Generator().manual_seed(7), dtype=torch.float32)
    resident_first = resident_pipeline._encode_avatar_audio(waveform, 0.5)
    resident_second = resident_pipeline._encode_avatar_audio(waveform, 0.5)
    del resident_pipeline, resident_vae

    gc.collect()
    torch.accelerator.empty_cache()
    torch.accelerator.synchronize(device)
    baseline_bytes = torch.accelerator.memory_allocated(device)

    weights_before = {k: v.clone() for k, v in pipeline.audio_vae.state_dict().items()}
    first = pipeline._encode_avatar_audio(waveform, 0.5)
    gc.collect()
    torch.accelerator.synchronize(device)
    after_first = torch.accelerator.memory_allocated(device)

    second = pipeline._encode_avatar_audio(waveform, 0.5)
    gc.collect()
    torch.accelerator.synchronize(device)
    after_second = torch.accelerator.memory_allocated(device)
    weights_after = pipeline.audio_vae.state_dict()

    assert after_first == baseline_bytes
    assert after_second == baseline_bytes
    for key, before_tensor in weights_before.items():
        torch.testing.assert_close(weights_after[key], before_tensor, rtol=0.0, atol=0.0)
    torch.testing.assert_close(resident_first, resident_second, rtol=0.0, atol=0.0)
    torch.testing.assert_close(first, resident_first, rtol=0.0, atol=0.0)
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", [_NVIDIA_CUDA], indirect=True)
def test_int8_linear_dynamic_m_odd_groups_and_swizzle_bit_exact(device: torch.device, monkeypatch) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda():
        pytest.skip("Requires NVIDIA CUDA GPU")

    generator = torch.Generator().manual_seed(17)
    cases = [
        (0, 2, 64, 128, torch.bfloat16),
        (1, 1, 64, 17, torch.bfloat16),
        (17, 3, 64, 129, torch.float16),
        (129, 5, 64, 255, torch.float32),
        (300, 7, 32, 384, torch.bfloat16),
        (300, 3, 48, 384, torch.bfloat16),
        (257, 3, 128, 300, torch.bfloat16),
        (4096, 170, 64, 128, torch.bfloat16),
        (4224, 170, 64, 128, torch.bfloat16),
    ]
    for m, groups, group_size, n, dtype in cases:
        k = groups * group_size
        x = torch.randn((m, k), generator=generator).to(device, dtype)
        w = torch.randint(-127, 128, (n, k), generator=generator, dtype=torch.int8).to(device)
        ws = (torch.rand((n, groups), generator=generator) * 0.02 + 1e-4).to(device, torch.float32)

        with monkeypatch.context() as mp:
            mp.setattr(gemm, "cuda_capability", lambda dev: (8, 0))
            baseline = gemm.int8_linear(x, w, ws)

        with monkeypatch.context() as mp:
            mp.setattr(gemm, "cuda_capability", lambda dev: (8, 9))
            candidate = gemm.int8_linear(x, w, ws)

        assert candidate.shape == baseline.shape
        assert candidate.dtype == baseline.dtype
        assert torch.equal(candidate.contiguous().view(torch.uint8), baseline.contiguous().view(torch.uint8))

        gate_up = torch.randn((m, 2 * k), generator=generator).to(device, dtype)
        for cast_intermediate in (True, False):
            with monkeypatch.context() as mp:
                mp.setattr(gemm, "cuda_capability", lambda dev: (8, 0))
                sw_baseline = gemm.swiglu_int8_linear(gate_up, w, ws, cast_intermediate=cast_intermediate)

            with monkeypatch.context() as mp:
                mp.setattr(gemm, "cuda_capability", lambda dev: (8, 9))
                sw_candidate = gemm.swiglu_int8_linear(gate_up, w, ws, cast_intermediate=cast_intermediate)

            assert sw_candidate.shape == sw_baseline.shape
            assert sw_candidate.dtype == sw_baseline.dtype
            assert torch.equal(
                sw_candidate.contiguous().view(torch.uint8),
                sw_baseline.contiguous().view(torch.uint8),
            )

    x_transposed = torch.randn((256, 32), generator=generator).to(device, torch.bfloat16).transpose(0, 1)
    x_sliced = torch.randn((64, 256), generator=generator).to(device, torch.bfloat16)[::2]
    w_nc = torch.randint(-127, 128, (192, 256), generator=generator, dtype=torch.int8).to(device)
    ws_nc = (torch.rand((192, 4), generator=generator) * 0.02 + 1e-4).to(device, torch.float32)
    assert torch.equal(
        gemm.int8_linear(x_sliced, w_nc, ws_nc).view(torch.uint8),
        gemm.int8_linear(x_sliced.contiguous(), w_nc, ws_nc).view(torch.uint8),
    )
    assert torch.equal(
        gemm.int8_linear(x_transposed, w_nc, ws_nc).view(torch.uint8),
        gemm.int8_linear(x_transposed.contiguous(), w_nc, ws_nc).view(torch.uint8),
    )
    gu_sliced = torch.randn((64, 512), generator=generator).to(device, torch.bfloat16)[::2]
    assert torch.equal(
        gemm.swiglu_int8_linear(gu_sliced, w_nc, ws_nc).view(torch.uint8),
        gemm.swiglu_int8_linear(gu_sliced.contiguous(), w_nc, ws_nc).view(torch.uint8),
    )

    q_bad = torch.zeros((16, 256), device=device, dtype=torch.int8)
    s_bad = torch.ones((16, 4), device=device, dtype=torch.float32)
    out_bad = torch.empty((16, 192), device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="transposed"):
        gemm._int8_matmul(q_bad, s_bad, w_nc, ws_nc, out_bad, autotune=False)
    with pytest.raises(ValueError, match="transposed"):
        gemm._int8_matmul(q_bad, s_bad.t(), w_nc, ws_nc, out_bad, autotune=False)

    def _cache_size(fn) -> int:
        caches = getattr(fn, "device_caches", None)
        if caches is not None:
            return sum(len(entry[0]) for entry in caches.values())
        return sum(len(entry) for entry in fn.cache.values())

    assert "M" in gemm._grouped_matmul.do_not_specialize
    assert "STRIDE_SA" in gemm._grouped_matmul.do_not_specialize
    w_dyn = torch.randint(-127, 128, (256, 256), generator=generator, dtype=torch.int8).to(device)
    ws_dyn = (torch.rand((256, 4), generator=generator) * 0.02 + 1e-4).to(device, torch.float32)
    gemm.int8_linear(torch.randn((128, 256), generator=generator).to(device, torch.bfloat16), w_dyn, ws_dyn)
    before = _cache_size(gemm._grouped_matmul)
    for m in (129, 130, 131, 200):
        gemm.int8_linear(torch.randn((m, 256), generator=generator).to(device, torch.bfloat16), w_dyn, ws_dyn)
        gemm.swiglu_int8_linear(torch.randn((m, 512), generator=generator).to(device, torch.bfloat16), w_dyn, ws_dyn)
    after = _cache_size(gemm._grouped_matmul)
    assert after == before


@pytest.mark.parametrize("device", [_NVIDIA_CUDA], indirect=True)
def test_int8_linear_cuda_graph_capture_and_replay_bit_exact(device: torch.device) -> None:
    from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda():
        pytest.skip("Requires NVIDIA CUDA GPU")

    generator = torch.Generator().manual_seed(29)
    layer = Int8Linear(256, 256, group_size=64).to(device)
    layer.weight.copy_(torch.randint(-127, 128, (256, 256), generator=generator, dtype=torch.int8).to(device))
    layer.weight_scale.copy_((torch.rand((256, 4), generator=generator) * 0.02 + 1e-4).to(device, torch.float32))

    static_x = torch.randn((160, 256), generator=generator).to(device, torch.bfloat16)
    _ = layer(static_x)
    current_omni_platform.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = layer(static_x)
    current_omni_platform.synchronize()

    for _ in range(2):
        fresh = torch.randn((160, 256), generator=generator).to(device, torch.bfloat16)
        static_x.copy_(fresh)
        graph.replay()
        current_omni_platform.synchronize()
        expected = layer(fresh)
        assert torch.equal(static_y.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("device", [_NVIDIA_CUDA], indirect=True)
def test_vidu_s3_video_codec_fast_path_interleaved_causal_parity(device: torch.device, monkeypatch) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import OmniAutoencoderKLWan
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
        is_encoder_installed,
        is_installed,
    )
    from vllm_omni.diffusion.models.vidu_s3.vae import ViduS3VideoCodec
    from vllm_omni.diffusion.vae_fast_path import apply_vae_fast_paths
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda():
        pytest.skip("Wan VAE fast path parity check requires NVIDIA CUDA")

    vae_kwargs = {
        "base_dim": 16,
        "decoder_base_dim": 8,
        "z_dim": 48,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 1,
        "temperal_downsample": [False, True, True],
        "is_residual": True,
        "patch_size": 2,
        "in_channels": 12,
        "out_channels": 12,
        "scale_factor_temporal": 4,
        "scale_factor_spatial": 16,
    }

    def _build_codec(state_dict: dict[str, torch.Tensor]) -> ViduS3VideoCodec:
        def _load_tiny(self, teacher, student):
            del self, teacher, student
            vae = OmniAutoencoderKLWan(**vae_kwargs)
            vae.load_state_dict(state_dict, strict=True)
            return vae.to(dtype=torch.bfloat16).eval().requires_grad_(False)

        monkeypatch.setattr(ViduS3VideoCodec, "load_vae", _load_tiny)
        return ViduS3VideoCodec(None, None, device=device)

    torch.manual_seed(0)
    template = OmniAutoencoderKLWan(**vae_kwargs).to(dtype=torch.bfloat16)
    state_dict = {k: v.detach().clone() for k, v in template.state_dict().items()}

    generator = torch.Generator().manual_seed(7)
    pixels = torch.randn((1, 3, 9, 32, 32), generator=generator).clamp(-1.0, 1.0).to(device, torch.bfloat16)
    windows = [torch.randn((1, 48, t, 2, 2), generator=generator).to(device, torch.float32) for t in (2, 1, 1)]

    def _run_sequence(codec: ViduS3VideoCodec):
        codec.reset_causal_state()
        encoded_video = codec.encode(pixels)
        decoded_windows = []
        reencoded_refs = []
        for idx, z in enumerate(windows):
            frames = codec.decode_chunk(z)
            decoded_windows.append(frames)
            if idx + 1 < len(windows):
                reencoded_refs.append(codec.encode(frames[:, :, -1:], image=True))
        return encoded_video, decoded_windows, reencoded_refs

    ref_codec = _build_codec(state_dict)
    ref_enc, ref_dec, ref_reenc = _run_sequence(ref_codec)

    lossless_codec = _build_codec(state_dict)
    apply_vae_fast_paths(
        lossless_codec,
        OmniDiffusionConfig(
            model=".",
            dtype=torch.bfloat16,
            enforce_eager=True,
            vae_fast_path="lossless",
            vae_encode_fast_path="lossless",
        ),
        platform=current_omni_platform,
    )
    assert is_installed(lossless_codec.vae)
    assert is_encoder_installed(lossless_codec.vae)
    fast_enc, fast_dec, fast_reenc = _run_sequence(lossless_codec)
    assert torch.equal(fast_enc, ref_enc)
    for got, expected in zip(fast_dec, ref_dec, strict=True):
        assert torch.equal(got, expected)
    for got, expected in zip(fast_reenc, ref_reenc, strict=True):
        assert torch.equal(got, expected)

    repeat_enc, repeat_dec, repeat_reenc = _run_sequence(lossless_codec)
    assert is_installed(lossless_codec.vae)
    assert is_encoder_installed(lossless_codec.vae)
    assert torch.equal(repeat_enc, ref_enc)
    for got, expected in zip(repeat_dec, ref_dec, strict=True):
        assert torch.equal(got, expected)
    for got, expected in zip(repeat_reenc, ref_reenc, strict=True):
        assert torch.equal(got, expected)

    cl_codec = _build_codec(state_dict)
    apply_vae_fast_paths(
        cl_codec,
        OmniDiffusionConfig(
            model=".",
            dtype=torch.bfloat16,
            enforce_eager=True,
            vae_fast_path="channels_last",
            vae_encode_fast_path="channels_last",
        ),
        platform=current_omni_platform,
    )
    assert is_installed(cl_codec.vae)
    assert is_encoder_installed(cl_codec.vae)
    cl_enc, cl_dec, cl_reenc = _run_sequence(cl_codec)
    assert torch.isfinite(cl_enc).all()
    assert torch.allclose(cl_enc, ref_enc, atol=5e-2, rtol=5e-2)
    for got, expected in zip(cl_dec, ref_dec, strict=True):
        assert torch.isfinite(got).all()
        assert torch.allclose(got, expected, atol=5e-2, rtol=5e-2)
    for got, expected in zip(cl_reenc, ref_reenc, strict=True):
        assert torch.isfinite(got).all()
        assert torch.allclose(got, expected, atol=5e-2, rtol=5e-2)


@pytest.fixture
def eagle_calls(device, monkeypatch):
    from vllm_omni.platforms.npu.models import vidu_s3

    op = vidu_s3._eagle_qkv_op()
    assert op is not None
    calls = []

    def observe(*args, **kwargs):
        result = op(*args, **kwargs)
        assert result is not None
        calls.append((kwargs, result))
        return result

    monkeypatch.setattr(vidu_s3, "_eagle_qkv_op", lambda: observe)
    return calls


@pytest.mark.parametrize("device", [_A5], indirect=True)
@pytest.mark.parametrize("widths", [(32, 48, 48), (32,)])
@pytest.mark.parametrize("save_kv", [True, False, None], ids=["cache", "no_cache", "refiner"])
def test_vidu_eagle_qkv(device, eagle_calls, monkeypatch, widths, save_kv) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels import rope
    from vllm_omni.platforms.npu.models import vidu_s3

    gen = torch.Generator().manual_seed(91)
    packed = torch.randn(13, 16, 3, 128, generator=gen, dtype=torch.bfloat16)
    packed[0, :, :2, :64], packed[0, :, :2, 64:] = 111 / 4096, 47 / 4096
    packed = packed.to(device)
    qw, kw = torch.randn(2, 128, generator=gen, dtype=torch.bfloat16).to(device).unbind()
    angles = torch.randn(13, sum(widths) // 2, generator=gen)
    angles[0] = 0
    phases = rope.RotaryPhases(angles.cos().to(device), angles.sin().to(device), widths)
    if save_kv is None:
        packed = packed[:, 8:] if widths == (32,) else packed
        run = partial(rope.apply_refiner_qkv, packed.unsqueeze(0), phases, qw, kw)
    else:
        run = partial(rope.apply_avatar_qkv, packed, phases, qw, kw, save_kv=save_kv)
    actual = run()
    assert len(eagle_calls) == 1
    options, result = eagle_calls[0]
    assert actual is result
    assert options["rotary_dim"] == list(widths) and options["epsilon"] == 1e-6
    if save_kv is None:
        assert options["output_bnsd"] and options["norm_out_fp32"] and "k_cache_mode" not in options
    else:
        assert not options["output_bnsd"] and options["norm_bf16_gain"] and options["k_cache_mode"] == int(save_kv)
    monkeypatch.setattr(vidu_s3, "_eagle_qkv_op", lambda: None)
    for got, ref in zip(actual, run(), strict=True):
        if ref is None:
            assert got is None
        else:
            assert got.dtype == ref.dtype == torch.bfloat16
            assert torch.equal(got.cpu().contiguous().view(torch.int16), ref.cpu().contiguous().view(torch.int16))


@pytest.mark.parametrize("device", [_A5], indirect=True)
@torch.inference_mode()
def test_vidu_refiner_without_audio(device, eagle_calls, monkeypatch) -> None:
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import video_rotary
    from vllm_omni.platforms.npu.models import vidu_s3

    attention = RefinerAttention(512, 4, avatar=False, quantized=False).to(device)
    video = torch.randn(1, 16, 512, device=device, dtype=torch.bfloat16)
    phases = video_rotary([(1, 4, 4)], 0, 128, device, mode="exp")
    actual, audio = attention(video, None, phases, None)
    assert len(eagle_calls) == 1 and audio is None
    monkeypatch.setattr(vidu_s3, "_eagle_qkv_op", lambda: None)
    torch.testing.assert_close(actual, attention(video, None, phases, None)[0], rtol=0, atol=0)


@_shared_devices
def test_vidu_qkv_fallback(device, monkeypatch) -> None:
    from vllm_omni.diffusion.models.vidu_s3.kernels import rope
    from vllm_omni.platforms.npu.models import vidu_s3

    monkeypatch.setattr(vidu_s3, "_eagle_qkv_op", lambda: None)
    packed = torch.randn(7, 4, 3, 128, dtype=torch.bfloat16, device=device)
    w = torch.ones(128, dtype=packed.dtype, device=device)
    phases = rope.temporal_rotary(0, 7, 32, device, mode="exp")
    q, k, v = (part.contiguous() for part in packed.unbind(-2))
    expected = tuple(rope.apply_rotary(x, phases, norm_weight=w, norm_bf16_gain=True) for x in (q, k))
    actual = rope.apply_avatar_qkv(packed, phases, w, w, save_kv=True)
    torch.testing.assert_close(actual, (*expected, v, k), rtol=0, atol=0)
    for batch in (1, 2):
        batched = packed.unsqueeze(0).expand(batch, -1, -1, -1, -1)
        q, k, v = batched.transpose(1, 2).unbind(-2)
        expected = tuple(rope.apply_rotary(x, phases, norm_weight=w, intermediate_cast=False) for x in (q, k))
        torch.testing.assert_close(rope.apply_refiner_qkv(batched, phases, w, w), (*expected, v), rtol=0, atol=0)
    monkeypatch.setattr(vidu_s3, "_eagle_qkv_op", lambda: pytest.fail("unsupported input reached Eagle"))
    empty = rope.RotaryPhases(phases.cos[:0], phases.sin[:0], phases.widths)
    assert vidu_s3.try_eagle_avatar_qkv(packed[:0], w, w, empty, save_kv=True) is None
    assert vidu_s3.try_eagle_refiner_qkv(packed.float(), w, w, phases) is None


@pytest.mark.cpu
def test_vidu_eagle_sdk_compatibility(monkeypatch, tmp_path) -> None:
    import sys
    from inspect import signature
    from types import SimpleNamespace

    from vllm_omni.platforms.npu.models import vidu_s3

    errors = [RuntimeError("invalid shape"), RuntimeError("EZ1008: The tiling function does not exist")]

    def op(*, rotary_dim, rope_fused, norm_bf16_gain, k_cache_mode, output_bnsd, norm_out_fp32):
        raise errors.pop(0)

    monkeypatch.setattr(vidu_s3, "is_a5", lambda: True)
    (tmp_path / "mindiesd.py").write_text("raise ImportError('missing SDK dependency')")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "mindiesd", raising=False)
    vidu_s3.prepare_pro_rope()
    ops = SimpleNamespace(eagle_split_norm_rope_concat_v2=op)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_ops=ops))
    native = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "mindiesd", native)
    resolve = vidu_s3._eagle_qkv_op.__wrapped__
    assert resolve() is None
    schema = SimpleNamespace(arguments=[SimpleNamespace(name="rope_sections")])
    native.eagle_split_norm_rope_concat_v2 = SimpleNamespace(default=SimpleNamespace(_schema=schema))
    assert resolve() is None
    params = signature(op).parameters
    schema.arguments = list(params.values())
    options = dict.fromkeys(params)
    invoke = resolve()
    with pytest.raises(RuntimeError, match="invalid shape"):
        invoke(**options)
    assert invoke(**options) is None
    assert invoke(**options) is None


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
@pytest.mark.parametrize("selected", [True, False])
@pytest.mark.parametrize("with_residual", [True, False])
def test_vidu_ascend_refiner_affine_parity(device, selected, with_residual, monkeypatch):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.vidu_s3.kernels.fused import refiner_affine
    from vllm_omni.platforms.npu.models import vidu_s3

    gen = torch.Generator().manual_seed(109)
    x = torch.randn(17, 128, generator=gen, dtype=torch.bfloat16).to(device)
    scale = torch.randn(2, 128, generator=gen).to(device)
    selector = torch.arange(17, device=device) % 2 if selected else None
    residual = x if with_residual else None
    if not selected:
        scale = scale[0]
    expected = refiner_affine(x, scale, residual, selector=selector)
    norm = Mock(wraps=vidu_s3.refiner_rms_norm)
    monkeypatch.setattr(vidu_s3, "refiner_rms_norm", norm)
    actual = refiner_affine(x, scale, residual, selector=selector, prefer_native=True)
    norm.assert_called_once()
    assert len(norm.call_args.args) == (1 if selected else 2)
    if not selected:
        torch.testing.assert_close(norm.call_args.args[1], scale)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
@pytest.mark.parametrize("rank", [0, 1])
def test_vidu_ascend_refiner_positions_to_block(device, rank, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as ref
    from vllm_omni.platforms.npu.models import vidu_s3

    monkeypatch.setattr(ref.dist, "get_world_size", lambda group: 3)
    monkeypatch.setattr(ref.dist, "get_rank", lambda group: rank)
    model = SimpleNamespace(
        task="avatar",
        patch_embed=[SimpleNamespace(out_features=128)],
        num_heads=1,
        cp_group=object(),
        rope_interpolate_factor=1,
    )
    selector, video_rope, audio_rope = ref.ViduS3DenseRefiner.prepare_positions(
        model, torch.empty(1, 1, 4, 1, 3, device=device), torch.empty(1, 2, 3, device=device)
    )
    indices = torch.tensor([0, 0, 0, 1] if rank == 0 else [1, 1, 1, 1], device=device)
    torch.testing.assert_close(torch.as_tensor(selector, device=device).expand_as(indices), indices)

    block = ref.RefinerBlock.__new__(ref.RefinerBlock)
    torch.nn.Module.__init__(block)
    block.self_attention = lambda video, audio, *_: (video, audio)
    block.x_mlp = block.a_mlp = torch.nn.Identity()
    block.x_modulation = torch.linspace(0.5, 1.5, 2 * 4 * 128, device=device).view(2, 4, 128)
    block.a_modulation = block.x_modulation[0]
    video = torch.ones(1, 4, 128, device=device, dtype=torch.bfloat16)
    audio = torch.ones(1, 3, 128, device=device, dtype=torch.bfloat16)
    expected = block(video, audio, indices, video_rope, audio_rope)
    norm = Mock(wraps=vidu_s3.refiner_rms_norm)
    monkeypatch.setattr(vidu_s3, "refiner_rms_norm", norm)
    actual = block(video, audio, selector, video_rope, audio_rope, use_ascend_kernels=True)
    torch.testing.assert_close(actual, expected)
    assert norm.call_count == 8
    folded = sum(len(call.args) == 2 for call in norm.call_args_list)
    assert folded == 4 if rank == 0 else folded >= 4


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("enabled", "device_type", "variant", "task", "precision", "quant_config", "expected"),
    [
        (True, "npu", "mini", "avatar", "int8", None, True),
        (False, "npu", "mini", "avatar", "int8", None, False),
        (True, "cpu", "mini", "avatar", "int8", None, False),
        (True, "cuda", "mini", "avatar", "int8", None, False),
        (True, "npu", "pro", "avatar", "int8", None, False),
        (True, "npu", "mini", "editing", "int8", None, False),
        (True, "npu", "mini", "avatar", "bf16", None, False),
        (True, "npu", "mini", "avatar", "int8", object(), False),
    ],
)
def test_vidu_ascend_kernel_dispatch(
    monkeypatch, caplog, enabled, device_type, variant, task, precision, quant_config, expected
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner
    from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3 as pipeline

    model = SimpleNamespace()
    monkeypatch.setattr(pipeline, "current_omni_platform", SimpleNamespace(is_cuda=lambda: False))
    monkeypatch.setattr(pipeline, "get_world_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(pipeline, "set_current_diffusion_config", lambda config: nullcontext())

    def build_refiner(**kwargs):
        model.use_ascend_kernels = kwargs["use_ascend_kernels"]
        return model

    monkeypatch.setattr(dense_refiner, "ViduS3DenseRefiner", build_refiner)
    pipe = pipeline.ViduS3Pipeline.__new__(pipeline.ViduS3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.variant = variant
    pipe.task = task
    pipe.od_config = None
    pipe.device = SimpleNamespace(type=device_type)
    pipe.checkpoint = SimpleNamespace(refiner="", refiner_precision=precision)
    pipe.fp8_linear = "off"
    pipe.refiner_quant_config = quant_config
    pipe.sm90_int8_kernel = False
    pipe.refiner_cuda_graph = False
    pipe.enable_ascend_refiner_kernels = enabled
    with caplog.at_level("WARNING"):
        assert pipeline.ViduS3Pipeline.load_refiner(pipe) is model
    assert model.use_ascend_kernels is expected
    if enabled and not expected:
        assert "Vidu S3 Ascend Refiner kernels requested, but skipped" in caplog.text


@pytest.mark.cpu
@pytest.mark.parametrize("enabled", [False, True])
def test_vidu_ascend_kernel_direct_forward(enabled):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import ViduS3DenseRefiner

    model = ViduS3DenseRefiner.__new__(ViduS3DenseRefiner)
    torch.nn.Module.__init__(model)
    model.use_ascend_kernels = enabled
    model.dtype = torch.float32
    model.task = "avatar"
    model.cp_group = None
    model.patch_embed = model.a_embed = torch.nn.Identity()
    state = torch.zeros(1, 2, 1, 2, 2)
    video = torch.zeros(1, 4, 2)
    block = Mock(return_value=(video, None))
    model.vidu_blocks = [block]
    model.final_layer = Mock(return_value=video)
    model.forward_with_positions(state, torch.zeros(1, 2, 1), (torch.zeros(4, dtype=torch.long), None, None))
    assert block.call_args.args[-1] is enabled
    assert model.final_layer.call_args.args[-1] is enabled


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_ascend_refiner_weighted_tiled_rotation(device, monkeypatch):
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import apply_rotary, video_rotary
    from vllm_omni.platforms.npu.models import vidu_s3

    if not vidu_s3.has_ascend_triton():
        pytest.skip("Requires Triton-Ascend")
    from vllm_omni.platforms.npu.models import vidu_s3_rotary

    gen = torch.Generator().manual_seed(42)
    x = torch.randn((1, 2, 42, 128), generator=gen, dtype=torch.bfloat16).to(device)
    phases = video_rotary([(2, 3, 7)], 1, 128, device, mode="exp")
    weight = torch.linspace(0.5, 1.5, 128, device=device)
    expected = apply_rotary(x, phases, norm_weight=weight, apply_norm=True, intermediate_cast=False)
    norm = Mock(wraps=vidu_s3.refiner_rms_norm)
    tiled = Mock(wraps=vidu_s3_rotary.video_rotary_bf16)
    monkeypatch.setattr(vidu_s3, "refiner_rms_norm", norm)
    monkeypatch.setattr(vidu_s3_rotary, "video_rotary_bf16", tiled)
    actual = apply_rotary(x, phases, norm_weight=weight, apply_norm=True, intermediate_cast=False, prefer_native=True)
    norm.assert_called_once()
    torch.testing.assert_close(norm.call_args.args[1], weight)
    tiled.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.001)


@pytest.mark.parametrize("device", _ASCEND, indirect=True)
def test_vidu_ascend_refiner_rotary_guards(device):
    from vllm_omni.platforms.npu.models import vidu_s3

    x = torch.empty(1, 2, 0, 128, device=device)
    assert vidu_s3.refiner_rms_norm(x).shape == x.shape
    if not vidu_s3.has_ascend_triton():
        pytest.skip("Requires Triton-Ascend")
    from vllm_omni.platforms.npu.models.vidu_s3_rotary import video_rotary_bf16

    table = x.new_empty(0, 64)
    out = video_rotary_bf16(x, table, table)
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="tables"):
        video_rotary_bf16(x, table, x.new_empty(0, 63))
    with pytest.raises(ValueError, match="device"):
        video_rotary_bf16(x, table.cpu(), table)


@pytest.mark.cpu
def test_vidu_ascend_rotary_core_count(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.platforms.npu.models import vidu_s3_rotary

    vidu_s3_rotary._device_vector_cores.cache_clear()
    fake_utils = SimpleNamespace(get_device_properties=lambda idx: {"num_vectorcore": 48})
    monkeypatch.setattr(
        vidu_s3_rotary,
        "triton",
        SimpleNamespace(runtime=SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(utils=fake_utils)))),
    )
    assert vidu_s3_rotary._max_video_rotary_programs(torch.device("cpu", 0)) == 48

    vidu_s3_rotary._device_vector_cores.cache_clear()
    monkeypatch.setattr(vidu_s3_rotary, "triton", SimpleNamespace())
    monkeypatch.setattr(
        vidu_s3_rotary.torch,
        "npu",
        SimpleNamespace(get_device_properties=lambda idx: SimpleNamespace(cube_core_num=24)),
        raising=False,
    )
    assert vidu_s3_rotary._max_video_rotary_programs(torch.device("cpu", 0)) == 48

    vidu_s3_rotary._device_vector_cores.cache_clear()
    monkeypatch.setattr(vidu_s3_rotary.torch, "npu", SimpleNamespace(), raising=False)
    assert vidu_s3_rotary._max_video_rotary_programs(torch.device("cpu", 0)) == vidu_s3_rotary._DEFAULT_MAX_PROGRAMS
    vidu_s3_rotary._device_vector_cores.cache_clear()
