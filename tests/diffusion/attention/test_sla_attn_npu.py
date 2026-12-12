# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight-free real MindIE-SD SLA smoke test; requires an Ascend runtime."""

import pytest
import torch

from tests.diffusion.attention.sla_reference import video_mask_reference
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata, VideoTokenLayout
from vllm_omni.diffusion.attention.backends.sla_attn import SLAAttentionImpl
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


def make_prefix_impl(precision, protect):
    return SLAAttentionImpl(
        num_heads=2,
        head_size=64,
        softmax_scale=0.125,
        prefix="blocks.0.attn",
        role="minimax_h3.dit",
        qkv_layout="BSND",
        backend_kwargs={"sla": {"precision": precision, "topk": 0.5, "protect_prefix_kv": protect}},
    )


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "length,keep",
    [(255, 1), (257, 1), (383, 2)],
    ids=["before-block-boundary", "after-block-boundary", "two-video-blocks"],
)
@torch.inference_mode()
def test_prefix_protection_selects_video_blocks_and_isolates_padding(
    monkeypatch, record_property, precision, length, keep
):
    if not current_omni_platform.is_npu():
        pytest.skip("Ascend NPU is required")
    impl = make_prefix_impl(precision, True)
    provider = impl.sla_module.to("npu")
    original = provider._sparse_attention
    masks = []

    def record_sparse(**kwargs):
        masks.append(kwargs["block_sparse_mask"].cpu())
        expected_dtype = torch.bfloat16 if precision == "bf16" else torch.float8_e4m3fn
        assert kwargs["query"].dtype == expected_dtype
        return original(**kwargs)

    monkeypatch.setattr(provider, "_sparse_attention", record_sparse)
    rng = torch.Generator().manual_seed(1)
    q, k, v = (
        (torch.randint(-8, 9, (1, 384, 2, 64), generator=rng) / 8).to(device="npu", dtype=torch.bfloat16)
        for _ in range(3)
    )
    prefix_length = 65
    lengths = torch.tensor([0, length], dtype=torch.int32, device="npu")
    metadata = AttentionMetadata(
        packed_padding=PackedPaddingMetadata(length, length, lengths, lengths),
        video_layout=VideoTokenLayout(prefix_len=prefix_length, latent_grid=(1, 1, length - prefix_length)),
    )
    baseline = impl.forward(q, k, v, metadata)
    k[:, length:] = 512
    v[:, length:] = -512
    changed = impl.forward(q, k, v, metadata)

    blocks = (length + 63) // 64
    assert len(masks) == 2 and masks[0].shape == (1, 2, blocks, blocks)
    torch.testing.assert_close(masks[0], masks[1], atol=0, rtol=0)
    assert torch.all(masks[0][..., :2] == 1)
    assert torch.all(masks[0][..., 2:].sum(-1) == keep)
    q_ref, k_ref = (x[:, :length].transpose(1, 2) for x in (q, k))
    expected = video_mask_reference(q_ref, k_ref, blkq=64, blkk=64, prefix_blocks=2, keep=keep)
    torch.testing.assert_close(masks[0][..., 2:], expected, atol=0, rtol=0)
    record_property("selected_video_blocks_per_query_block", keep)
    assert torch.isfinite(baseline).all()
    torch.testing.assert_close(baseline[:, :length], changed[:, :length], atol=0, rtol=0)
    assert torch.count_nonzero(baseline[:, length:]) == 0
    assert torch.count_nonzero(changed[:, length:]) == 0
    record_property("valid_output_max_abs_diff", (baseline[:, :length] - changed[:, :length]).abs().max().item())


@torch.inference_mode()
def test_bf16_explicit_mask_parity_with_nonzero_projection():
    if not current_omni_platform.is_npu():
        pytest.skip("Ascend NPU is required")
    ordinary = make_prefix_impl("bf16", False).sla_module.to("npu")
    explicit_mask = make_prefix_impl("bf16", True).sla_module.to("npu")
    rng = torch.Generator().manual_seed(42)
    weight = torch.randn(64, 64, generator=rng) * 0.1
    bias = torch.linspace(-0.125, 0.125, 64)
    ordinary.proj_l.weight.copy_(weight.to("npu"))
    ordinary.proj_l.bias.copy_(bias.to("npu"))
    explicit_mask.load_state_dict(ordinary.state_dict(), strict=True)
    assert tuple(explicit_mask.state_dict()) == ("proj_l.weight", "proj_l.bias")
    q, k, v = (torch.randn(1, 2, 259, 64, generator=rng).to(device="npu", dtype=torch.bfloat16) for _ in range(3))
    torch.testing.assert_close(explicit_mask(q, k, v), ordinary(q, k, v), atol=0, rtol=0)


@pytest.mark.parametrize(
    "dimension,block,length,selected_blocks",
    [(64, 64, 1280, 1), (128, 64, 1313, 1), (128, 128, 2627, 1), pytest.param(64, 128, 2577, 2, id="two-kv-blocks")],
)
@torch.inference_mode()
def test_fp8_sla_matches_independent_block_reference(
    monkeypatch, record_property, dimension, block, length, selected_blocks
):
    if not current_omni_platform.is_npu():
        pytest.skip("Ascend NPU is required")
    from tests.diffusion.attention.sla_reference import (
        fp8_block_reference,
        linear_reference,
        sparse_reference,
    )

    generator = torch.Generator().manual_seed(107)
    total = length + block
    tensors = []
    for index in range(3):
        data = torch.randn(1, total, 2, dimension, generator=generator)
        magnitudes = torch.exp2((torch.arange(total) // block % 5).float() - 2)
        data *= magnitudes[None, :, None, None] * torch.tensor([0.5, 1.5])[None, None, :, None]
        data *= (0.25, 0.25, 1.0)[index]
        data[:, length:] = 512
        tensors.append(data.to(device="npu", dtype=torch.bfloat16))
    q, k, v = tensors
    impl = SLAAttentionImpl(
        num_heads=2,
        head_size=dimension,
        softmax_scale=dimension**-0.5,
        prefix="blocks.0.attn",
        role="minimax_h3.dit",
        qkv_layout="BSND",
        backend_kwargs={"sla": {"precision": "fp8", "topk": 0.05 * selected_blocks, "blkq": block, "blkk": block}},
    )
    provider = impl.sla_module.to("npu")
    count = (length + block - 1) // block
    mask = torch.zeros(1, 2, count, count, dtype=torch.int8)
    for head in range(2):
        for row in range(count):
            for offset in range(selected_blocks):
                index = (row * 7 + head * 3 + count - 1 + offset * (count // selected_blocks)) % count
                mask[0, head, row, index] = 1

    def select(q_arg, k_arg, *_args):
        assert q_arg.shape == k_arg.shape == (1, 2, length, dimension)
        return mask.to("npu"), None, selected_blocks

    monkeypatch.setattr(provider, "_block_map", select)
    kernel = provider._sparse_attention
    kernel_outputs = []
    kernel_arguments = []

    def record_sparse(**kwargs):
        result = kernel(**kwargs)
        kernel_arguments.append(kwargs)
        kernel_outputs.append(result[0].float().cpu())
        return result

    monkeypatch.setattr(provider, "_sparse_attention", record_sparse)
    weight = torch.randn(dimension, dimension, generator=generator) * 0.1
    bias = torch.linspace(-0.2, 0.3, dimension)
    provider.proj_l.weight.copy_(weight.to("npu"))
    provider.proj_l.bias.copy_(bias.to("npu"))
    cu = torch.tensor([0, length], dtype=torch.int32, device="npu")
    metadata = AttentionMetadata(packed_padding=PackedPaddingMetadata(length, length, cu, cu))
    q_ref, k_ref, v_ref = (tensor[:, :length].transpose(1, 2).contiguous() for tensor in tensors)
    quantized = [fp8_block_reference(tensor, block) for tensor in (q_ref, k_ref, v_ref)]
    rounded = [item[0] for item in quantized]
    scales = tuple(item[1] for item in quantized)
    sparse = sparse_reference(
        rounded[0], rounded[1], rounded[2], mask, block, block, precision="fp8", dequant_scales=scales
    )
    linear = linear_reference(q_ref, k_ref, v_ref, weight, bias)
    expected = (sparse.to(torch.bfloat16) + linear.to(torch.bfloat16)).float()
    actual = impl.forward(q, k, v, metadata)
    assert len(kernel_outputs) == 1
    actual_mask = kernel_arguments[0]["block_sparse_mask"].cpu()
    torch.testing.assert_close(actual_mask, mask, atol=0, rtol=0)
    assert torch.all(actual_mask.sum(-1) == selected_blocks)
    record_property("selected_kv_blocks_per_query_block", selected_blocks)
    for name, scale_name, (values, block_scales) in zip(
        ("query", "key", "value"), ("q_dequant_scale", "k_dequant_scale", "v_dequant_scale"), quantized
    ):
        encoded = kernel_arguments[0][name].cpu().view(torch.float8_e4m3fn).float()
        torch.testing.assert_close(encoded[:, :, :length], values, atol=0, rtol=0)
        torch.testing.assert_close(
            kernel_arguments[0][scale_name].float().cpu().reshape_as(block_scales), block_scales, atol=0, rtol=0
        )
    sparse_error = kernel_outputs[0] - sparse
    record_property("fp8_sparse_reference_max_abs", sparse_error.abs().max().item())
    record_property("fp8_sparse_reference_relative_l2", (sparse_error.norm() / sparse.norm()).item())
    torch.testing.assert_close(kernel_outputs[0], sparse, atol=0.02, rtol=0.02)
    bf16_arguments = {
        key: value
        for key, value in kernel_arguments[0].items()
        if key
        not in {"q_dequant_scale", "k_dequant_scale", "v_dequant_scale", "quant_mode", "q_dtype", "k_dtype", "v_dtype"}
    }
    bf16_arguments.update(query=q_ref, key=k_ref, value=v_ref)
    bf16_output, _ = kernel(**bf16_arguments)
    valid = actual[:, :length].transpose(1, 2).float().cpu()
    error = (valid - expected).abs()
    record_property("fp8_reference_max_abs", error.max().item())
    record_property("fp8_reference_relative_l2", (error.norm() / expected.norm().clamp_min(1e-8)).item())
    record_property(
        "fp8_reference_cosine", torch.nn.functional.cosine_similarity(valid.flatten(), expected.flatten(), dim=0).item()
    )
    bf16_sparse = sparse_reference(q_ref, k_ref, v_ref, mask, block, block, precision="bf16")
    bf16_error = bf16_output.float().cpu() - bf16_sparse
    record_property("bf16_sparse_reference_max_abs", bf16_error.abs().max().item())
    record_property("bf16_sparse_reference_relative_l2", (bf16_error.norm() / bf16_sparse.norm()).item())
    torch.testing.assert_close(bf16_output.float().cpu(), bf16_sparse, atol=0.02, rtol=0.02)
    record_property("fp8_vs_bf16_sparse_relative_l2", ((sparse - bf16_sparse).norm() / bf16_sparse.norm()).item())
    torch.testing.assert_close(valid, expected, atol=0.02, rtol=0.02)
    assert torch.count_nonzero(actual[:, length:]) == 0
    wrong_scales = tuple(scale.clone() for scale in scales)
    first_selected = mask[0, 0, 0].nonzero().flatten()[0].item()
    wrong_scales[2][0, 0, first_selected] *= 2
    wrong = sparse_reference(
        rounded[0], rounded[1], rounded[2], mask, block, block, precision="fp8", dequant_scales=wrong_scales
    )
    assert not torch.allclose(valid, wrong + linear, atol=0.02, rtol=0.02)
    assert not torch.allclose(valid, sparse, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_real_mindiesd_sla_projection_and_padding(precision):
    if not current_omni_platform.is_npu():
        pytest.skip("Ascend NPU is required")
    impl = SLAAttentionImpl(
        num_heads=2,
        head_size=128,
        softmax_scale=128**-0.5,
        prefix="blocks.0.attn",
        role="minimax_h3.dit",
        qkv_layout="BSND",
        backend_kwargs={"sla": {"precision": precision}},
    )
    impl.sla_module.to("npu")
    q, k, v = (torch.randn(1, 1536, 2, 128, device="npu", dtype=torch.bfloat16) for _ in range(3))
    cu = torch.tensor([0, 1280], dtype=torch.int32, device="npu")
    md = AttentionMetadata(packed_padding=PackedPaddingMetadata(1280, 1280, cu, cu))
    calls = []
    handle = impl.sla_module.register_forward_hook(lambda module, args, result: calls.append(args[0].shape))
    try:
        with torch.no_grad():
            impl.sla_module.proj_l.weight.zero_()
            impl.sla_module.proj_l.bias.zero_()
            baseline = impl.forward(q, k, v, md)
            impl.sla_module.proj_l.bias.fill_(1)
            projected = impl.forward(q, k, v, md)
    finally:
        handle.remove()
    assert calls == [torch.Size([1, 2, 1280, 128])] * 2
    assert torch.count_nonzero(baseline[:, :1280]) > 0
    assert torch.isfinite(projected).all()
    assert torch.count_nonzero(projected[:, 1280:]) == 0
    torch.testing.assert_close(projected[:, :1280], baseline[:, :1280] + 1, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
@pytest.mark.parametrize("config_role", ["self", "minimax_h3.dit"])
@pytest.mark.parametrize("role", ["self", "minimax_h3.dit"])
def test_h3_loader_and_shared_dispatch_reach_real_sla(monkeypatch, precision, config_role, role):
    if not current_omni_platform.is_npu():
        pytest.skip("Ascend NPU is required")
    from torch import nn

    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeLinear
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

    monkeypatch.setattr(blocks, "QKVParallelLinear", _FakeLinear)
    monkeypatch.setattr(blocks, "RowParallelLinear", _FakeLinear)
    config = OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig(
            default={"backend": "FLASH_ATTN"},
            per_role={config_role: {"backend": "SLA_ATTN", "sla": {"precision": precision}}},
        )
    )
    with set_current_diffusion_config(config):
        attn = blocks.MiniMaxH3Attention(
            blocks.MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=128, hidden_size=256),
            None,
            prefix="blocks.0.attn",
            role=role,
            role_category="self",
        ).to("npu")
    assert attn.attention.attn_backend.get_name() == "SLA_ATTN"
    assert attn.sla_module is attn.attention.attention.sla_module
    dit = h3.MiniMaxH3DiTModel.__new__(h3.MiniMaxH3DiTModel)
    nn.Module.__init__(dit)
    block = nn.Module()
    block.attn = attn
    dit.blocks = nn.ModuleList([block])
    prefix = "blocks.0.attn.sla_module.proj_l."
    weight = torch.zeros(128, 128)
    bias = torch.zeros(128)
    assert dit.load_weights([(prefix + "weight", weight), (prefix + "bias", bias)]) == {
        prefix + "weight",
        prefix + "bias",
    }
    q, k, v = (torch.randn(1536, 2, 128, device="npu", dtype=torch.bfloat16) for _ in range(3))
    cu = torch.tensor([0, 1280, 1536], dtype=torch.int32, device="npu")
    calls = []
    handle = attn.sla_module.register_forward_hook(lambda module, args, result: calls.append(args[0].shape))
    try:
        with torch.no_grad():
            baseline = attn._run_packed_attention(q, k, v, cu_seqlens=cu, max_seqlen=1280, packed_total=1536)
            dit.load_weights([(prefix + "weight", weight), (prefix + "bias", bias + 1)])
            projected = attn._run_packed_attention(q, k, v, cu_seqlens=cu, max_seqlen=1280, packed_total=1536)
    finally:
        handle.remove()
    assert calls == [torch.Size([1, 2, 1280, 128])] * 2
    assert torch.count_nonzero(baseline[:1280]) > 0
    assert torch.isfinite(projected).all()
    assert torch.count_nonzero(projected[1280:]) == 0
    torch.testing.assert_close(projected[:1280], baseline[:1280] + 1, atol=0.02, rtol=0.02)
