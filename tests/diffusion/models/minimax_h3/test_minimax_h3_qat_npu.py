# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real H3 QKV/output MXFP4 kernels followed by the real MindIE-SD SLA."""

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


@pytest.fixture(scope="module")
def h3_npu_parallel(tmp_path_factory):
    torch_npu = pytest.importorskip("torch_npu")
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    if not torch.npu.is_available() or "Ascend950" not in torch.npu.get_device_name(0):
        pytest.skip("H3 MXFP4/SLA integration requires Ascend A5")
    torch.npu.set_device(0)
    rendezvous = tmp_path_factory.mktemp("h3-qat-hccl") / "rendezvous"
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=rendezvous.as_uri(), backend="hccl"
    )
    initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    try:
        yield torch_npu
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize(
    "serialized,scale_alg,fake",
    [
        (False, 0, None),
        (True, 0, None),
        (False, 2, None),
        (True, 2, None),
        (False, 0, "e2m1_rne"),
        (False, 0, "mxfp4_c7"),
        (False, 0, "native-c7"),
    ],
    ids=[
        "ocp-online",
        "ocp-serialized",
        "uos-online",
        "uos-serialized",
        "fake-reference",
        "fake-c7",
        "native-c7-sla-fp8",
    ],
)
@torch.inference_mode()
def test_h3_mxfp4_linears_and_sla_match_representable_reference(
    h3_npu_parallel, monkeypatch, serialized, scale_alg, fake
):
    pytest.importorskip(
        "vllm_omni.diffusion.attention.backends.sla_attn",
        reason="Real SLA composition requires the SLA backend from PR #11089",
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config, NPUMxfp4LinearMethod
    from vllm_omni.quantization.mxfp4_fake_config import DiffusionMXFP4FakeConfig, MXFP4FakeLinearMethod

    torch_npu = h3_npu_parallel
    native_c7 = fake == "native-c7"
    if native_c7:
        fake = None
    config = (
        DiffusionMXFP4FakeConfig(recipe=fake)
        if fake
        else DiffusionMXFP4Config(
            is_checkpoint_mxfp4_serialized=serialized,
            require_smooth_scale=serialized,
            mxfp4_scale_alg=scale_alg,
            mxfp4_recipe="mxfp4_c7" if native_c7 else "default",
        )
    )
    od_config = OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig(
            default={"backend": "FLASH_ATTN"},
            per_role={
                "self": {"backend": "SLA_ATTN", "sla": {"topk": 0.05, **({"precision": "fp8"} if native_c7 else {})}}
            },
        )
    )
    arch = blocks.MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=128, hidden_size=256)
    with set_current_diffusion_config(od_config), set_default_torch_dtype(torch.bfloat16), torch.device("npu"):
        attention = blocks.MiniMaxH3Attention(arch, config, prefix="blocks.0.attn")
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    block = nn.Module()
    block.attn = attention
    model.blocks = nn.ModuleList([block])
    model.arch = arch
    model._serialized_mxfp4 = serialized

    values = {}
    qkv = torch.tensor([1, 2, 4, 8, 16, 32], dtype=torch.float32).repeat_interleave(128)[:, None] / 64
    qkv = qkv.expand(768, 256).to(torch.bfloat16)
    for name, param in model.named_parameters():
        value = torch.ones(param.shape, dtype=param.dtype, device="cpu")
        if "sla_module.proj_l" in name:
            value.zero_()
        elif name.endswith("qkv_proj.weight"):
            value = torch.full_like(qkv, 4) if serialized else qkv
        elif name.endswith("out_proj.weight"):
            value.fill_(4 if serialized else 1 / 64)
        elif name.endswith("qkv_proj.weight_scale"):
            value = torch.arange(119, 125, dtype=torch.uint8).repeat_interleave(128)[:, None].expand(768, 8)
        elif name.endswith("out_proj.weight_scale"):
            value.fill_(119)
        values[name] = value
    loaded = model.load_weights(values.items())
    assert values.keys() <= loaded
    for linear in (attention.qkv_proj, attention.out_proj):
        assert isinstance(linear.quant_method, MXFP4FakeLinearMethod if fake else NPUMxfp4LinearMethod)
        linear.quant_method.process_weights_after_loading(linear)
        if fake:
            assert linear.weight.dtype == torch.bfloat16
        else:
            assert linear.weight.dtype in (torch.uint8, torch.int8)
            assert linear.weight.numel() * 2 == linear.output_size_per_partition * linear.input_size_per_partition
            assert linear.weight_scale.numel() > 0
    assert attention.sla_module.proj_l.weight.is_floating_point()
    assert isinstance(attention.sla_module.proj_l, nn.Linear)

    kernel = torch_npu.npu_quant_matmul
    calls = []

    def record_kernel(*args, **kwargs):
        calls.append((kwargs["x1_dtype"], kwargs["x2_dtype"]))
        return kernel(*args, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_quant_matmul", record_kernel)
    x = torch.full((1536, 256), 1 / 64, dtype=torch.bfloat16, device="npu")
    lengths = torch.tensor([0, 1280, 1536], dtype=torch.int32, device="npu")
    output = attention(x, rope_table=None, cu_seqlens=lengths, max_seqlen=1280, packed_total=1536)
    torch.npu.synchronize()
    assert calls == ([] if fake else [(torch_npu.float4_e2m1fn_x2, torch_npu.float4_e2m1fn_x2)] * 2)
    assert output.shape == x.shape and output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    torch.testing.assert_close(
        output[:1280].cpu(), torch.full((1280, 256), 4.5, dtype=torch.bfloat16), atol=0.04, rtol=0
    )
    assert torch.count_nonzero(output[1280:]) == 0


@pytest.mark.parametrize("recipe", ["e2m1_rne", "mxfp4_c7"])
@torch.inference_mode()
def test_fake_reference_rounding_matches_cpu_on_npu(h3_npu_parallel, recipe):
    from vllm_omni.quantization.mxfp4_fake_config import fake_quantize_mxfp4

    x = torch.zeros(4, 64, dtype=torch.bfloat16)
    x[:, :9] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6, 0.7])
    x[2, 8] = 0.2490234375
    x[3, 7] = 7.5
    x[1] *= -8
    x[:, 32:] = x[:, :32] / 16
    expected = fake_quantize_mxfp4(x, recipe)
    actual = fake_quantize_mxfp4(x.to("npu"), recipe).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.count_nonzero(actual != x) > 0


@pytest.mark.parametrize("recipe,expected", [("e2m1_rne", 36.0), ("mxfp4_c7", 36.25)])
@torch.inference_mode()
def test_h3_fake_linears_load_and_execute_without_sla(h3_npu_parallel, recipe, expected):
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
    from vllm_omni.quantization.mxfp4_fake_config import DiffusionMXFP4FakeConfig, MXFP4FakeLinearMethod

    config = DiffusionMXFP4FakeConfig(recipe=recipe)
    od_config = OmniDiffusionConfig(diffusion_attention_config=AttentionConfig(default={"backend": "FLASH_ATTN"}))
    arch = blocks.MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=128, hidden_size=256)
    with set_current_diffusion_config(od_config), set_default_torch_dtype(torch.bfloat16), torch.device("npu"):
        attention = blocks.MiniMaxH3Attention(arch, config, prefix="blocks.0.attn")
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    block = nn.Module()
    block.attn = attention
    model.blocks = nn.ModuleList([block])
    model.arch = arch
    model._serialized_mxfp4 = False
    values = {}
    for name, param in model.named_parameters():
        value = torch.ones(param.shape, dtype=param.dtype, device="cpu")
        if name.endswith(("qkv_proj.weight", "out_proj.weight")):
            value.zero_()
            value[:, :2] = torch.tensor([6, 0.25])
        elif name.endswith("bias"):
            value.zero_()
        values[name] = value
    assert values.keys() <= model.load_weights(values.items())
    x = torch.zeros(2, 256, device="npu", dtype=torch.bfloat16)
    x[:, :2] = torch.tensor([6, 0.25], device="npu")
    for linear in (attention.qkv_proj, attention.out_proj):
        assert isinstance(linear.quant_method, MXFP4FakeLinearMethod)
        linear.quant_method.process_weights_after_loading(linear)
        output, _ = linear(x)
        torch.testing.assert_close(output.cpu(), torch.full_like(output.cpu(), expected), atol=0, rtol=0)
        assert linear.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("selector", ["fixed", "production"])
@torch.inference_mode()
def test_native_c7_fp8_sla_nonconstant_reference(h3_npu_parallel, monkeypatch, record_property, selector):
    pytest.importorskip(
        "vllm_omni.diffusion.attention.backends.sla_attn",
        reason="FP8 SLA composition requires PR #11089",
    )
    reference = pytest.importorskip(
        "tests.diffusion.attention.sla_reference",
        reason="Independent SLA reference requires the numerical tests from PR #11089",
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    from tests.diffusion.quantization.test_mxfp4_c7_packed import reference as c7_qdq
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config

    config = DiffusionMXFP4Config(mxfp4_recipe="mxfp4_c7")
    od_config = OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig(
            default={"backend": "FLASH_ATTN"},
            per_role={"self": {"backend": "SLA_ATTN", "sla": {"precision": "fp8", "topk": 0.05}}},
        )
    )
    arch = blocks.MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=128, hidden_size=256)
    with set_current_diffusion_config(od_config), set_default_torch_dtype(torch.bfloat16), torch.device("npu"):
        attention = blocks.MiniMaxH3Attention(arch, config, prefix="blocks.0.attn")
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    block = nn.Module()
    block.attn = attention
    model.blocks = nn.ModuleList([block])
    model.arch = arch
    model._serialized_mxfp4 = False
    generator = torch.Generator().manual_seed(217)
    values = {}
    for name, param in model.named_parameters():
        if name.endswith(("qkv_proj.weight", "out_proj.weight")):
            value = torch.randn(param.shape, generator=generator) * 0.04
        elif "sla_module.proj_l.weight" in name:
            value = torch.randn(param.shape, generator=generator) * 0.08
        elif name.endswith("bias"):
            value = torch.linspace(-0.2, 0.3, param.numel()).reshape(param.shape)
        else:
            value = torch.linspace(0.9, 1.1, param.numel()).reshape(param.shape)
        values[name] = value.to(param.dtype)
    if selector == "production":
        structured = torch.zeros(2, 3, 128, 256, dtype=torch.bfloat16)
        for head in range(2):
            structured[head, 0, :64, 1] = 1
            structured[head, 1, :64, 2 + head] = 1
            structured[head, 1, 64:, 0] = 1
            structured[head, 2, :64, 4] = 1
            structured[head, 2, 64:, 4] = -1
        values["blocks.0.attn.qkv_proj.weight"] = structured.reshape(768, 256)
        values["blocks.0.attn.out_proj.weight"] = torch.eye(256, dtype=torch.bfloat16)
        for name in ("q_norm", "k_norm"):
            values[f"blocks.0.attn.{name}.weight"].fill_(1)
    assert values.keys() <= model.load_weights(values.items())
    for linear in (attention.qkv_proj, attention.out_proj):
        linear.quant_method.process_weights_after_loading(linear)
        assert linear.weight.dtype in (torch.int8, torch.uint8)

    length, total = (1280 if selector == "production" else 1313), 1408
    x = (torch.randn(total, 256, generator=generator) * 0.3).to(torch.bfloat16)
    if selector == "production":
        x.zero_()
        block_ids = torch.arange(length) // 64
        x[:length, 0] = 1
        x[:length, 1] = torch.where(block_ids % 2 == 0, 1, -1)
        x[:length, 2] = (block_ids == 3).float() - (block_ids == 11).float()
        x[:length, 3] = (block_ids == 7).float() - (block_ids == 17).float()
        x[:length, 4] = (block_ids % 5 - 2).float() / 4
    x[length:] = 256
    qkv_weight = values["blocks.0.attn.qkv_proj.weight"].reshape(2, 3, 128, 256)
    qkv_weight = qkv_weight.permute(1, 0, 2, 3).reshape(768, 256)
    projected = torch.nn.functional.linear(c7_qdq(x[:length]), c7_qdq(qkv_weight))
    q, k, v = (part.reshape(length, 2, 128) for part in projected.chunk(3, -1))
    for tensor, name, norm in ((q, "q_norm", attention.q_norm), (k, "k_norm", attention.k_norm)):
        normalized = tensor.float() * torch.rsqrt(
            tensor.float().square().mean(-1, keepdim=True) + norm.variance_epsilon
        )
        tensor.copy_((normalized * values[f"blocks.0.attn.{name}.weight"].float()).to(torch.bfloat16))
    expected_qkv = tuple(tensor.transpose(0, 1).unsqueeze(0).contiguous() for tensor in (q, k, v))
    blocks_count = (length + 63) // 64
    mask = torch.zeros(1, 2, blocks_count, blocks_count, dtype=torch.int8)
    if selector == "production":
        ref_q, ref_k = (tensor.float() for tensor in expected_qkv[:2])
        ref_k = ref_k - ref_k.mean(-2, keepdim=True)
        pooled_q = ref_q.reshape(1, 2, blocks_count, 64, 128).mean(-2)
        pooled_k = ref_k.reshape(1, 2, blocks_count, 64, 128).mean(-2)
        scores = pooled_q @ pooled_k.transpose(-1, -2)
        best = scores.topk(2, dim=-1)
        margin = (best.values[..., 0] - best.values[..., 1]).min().item()
        assert margin > 1.0
        mask.scatter_(-1, best.indices[..., :1], 1)
        expected_indices = torch.tensor([[3, 11], [7, 17]])[:, torch.arange(blocks_count) % 2]
        torch.testing.assert_close(best.indices[0, ..., 0], expected_indices, atol=0, rtol=0)
        record_property("selector_min_score_margin", margin)
    else:
        for head in range(2):
            for row in range(blocks_count):
                mask[0, head, row, (7 * row + 3 * head + 20) % blocks_count] = 1
    production_select = attention.sla_module._block_map
    selector_calls = []

    def select(q_arg, k_arg, *args):
        selector_calls.append(selector)
        for actual, expected in zip((q_arg, k_arg), expected_qkv[:2]):
            torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.02)
        if selector == "production":
            selected, indices, kept = production_select(q_arg, k_arg, *args)
            torch.testing.assert_close(selected.cpu(), mask, atol=0, rtol=0)
            torch.testing.assert_close(indices.cpu(), best.indices[..., :1], atol=0, rtol=0)
            assert kept == 1
            return selected, indices, kept
        return mask.to("npu"), None, 1

    monkeypatch.setattr(attention.sla_module, "_block_map", select)
    fp4_calls, fp8_calls = [], []
    matmul = h3_npu_parallel.npu_quant_matmul
    sparse = attention.sla_module._sparse_attention

    def record_matmul(*args, **kwargs):
        fp4_calls.append((kwargs["x1_dtype"], kwargs["x2_dtype"]))
        return matmul(*args, **kwargs)

    def record_sparse(**kwargs):
        fp8_calls.append((kwargs["quant_mode"], kwargs["q_dtype"], kwargs["k_dtype"], kwargs["v_dtype"]))
        return sparse(**kwargs)

    monkeypatch.setattr(h3_npu_parallel, "npu_quant_matmul", record_matmul)
    monkeypatch.setattr(attention.sla_module, "_sparse_attention", record_sparse)
    cu = torch.tensor([0, length, total], dtype=torch.int32, device="npu")
    actual = attention(x.to("npu"), rope_table=None, cu_seqlens=cu, max_seqlen=length, packed_total=total).cpu()
    assert fp4_calls == [(h3_npu_parallel.float4_e2m1fn_x2, h3_npu_parallel.float4_e2m1fn_x2)] * 2
    assert fp8_calls == [(1, *([h3_npu_parallel.float8_e4m3fn] * 3))]
    rounded = [reference.fp8_roundtrip_reference(tensor.to("npu"), 64) for tensor in expected_qkv]
    sparse_expected = reference.sparse_reference(*rounded, mask, 64, 64)
    linear_expected = reference.linear_reference(
        *expected_qkv, values["blocks.0.attn.sla_module.proj_l.weight"], values["blocks.0.attn.sla_module.proj_l.bias"]
    )
    hidden = sparse_expected.to(torch.bfloat16) + linear_expected.to(torch.bfloat16)
    hidden = hidden.squeeze(0).transpose(0, 1).reshape(length, 256)
    expected = torch.nn.functional.linear(c7_qdq(hidden), c7_qdq(values["blocks.0.attn.out_proj.weight"]))
    assert selector_calls == [selector]
    record_property("native_c7_dispatch_count", len(fp4_calls))
    record_property("fp8_sla_dispatch_count", len(fp8_calls))
    record_property("production_selector_calls", int(selector == "production"))
    record_property("native_composition_max_abs", (actual[:length] - expected).abs().max().item())
    torch.testing.assert_close(actual[:length], expected, atol=0.04, rtol=0.02)
    assert torch.count_nonzero(actual[length:]) == 0
    assert actual[:length].float().std() > 0.01
