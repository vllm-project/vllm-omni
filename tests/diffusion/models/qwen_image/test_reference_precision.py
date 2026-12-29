# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.utils import default_unquantized_gemm

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.selector import get_attn_backend_for_capability
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer as qwen
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture
def single_rank(monkeypatch):
    from types import SimpleNamespace

    from vllm.distributed import parallel_state as vllm_parallel_state

    # Real upstream linears and loaders; this test does not perform TP communication.
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vllm_parallel_state, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=1))
    monkeypatch.setattr(qwen, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setattr(qwen, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(qwen.envs, "VLLM_BATCH_INVARIANT", False)


def _loaded_qkv(dtype, device, bias=True):
    generator = torch.Generator(device=device).manual_seed(2026)
    with torch.device(device):
        layer = linear.QKVParallelLinear(
            hidden_size=32,
            head_size=8,
            total_num_heads=4,
            total_num_kv_heads=2,
            params_dtype=dtype,
            bias=bias,
            disable_tp=True,
        )
    shards = []
    for name, size in zip(("q", "k", "v"), layer.output_partition_sizes):
        weight = torch.randn(size, 32, generator=generator, device=device, dtype=dtype) / 8
        offset = torch.randn(size, generator=generator, device=device, dtype=dtype) / 8 if bias else None
        layer.weight.weight_loader(layer.weight, weight, name)
        if offset is not None:
            layer.bias.weight_loader(layer.bias, offset, name)
        shards.append((weight, offset))
    # Exercise the upstream method with a noncontiguous, batched input.
    x = torch.randn(2, 3, 64, generator=generator, device=device, dtype=dtype)[..., ::2]
    return layer, x, shards


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_text_qkv_cpu_fallback_matches_real_layer(single_rank, monkeypatch, dtype):
    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda _backend: default_unquantized_gemm)
    layer, x, _ = _loaded_qkv(dtype, "cpu")
    original = layer.quant_method
    expected, _ = layer(x)
    layer.quant_method = qwen._ReferenceTextQKVMethod(original)

    assert layer.quant_method._gemm_impl is original._gemm_impl
    actual, _ = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu
def test_torch_sdpa_resolves_to_reference_backend_name():
    config = AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA"))
    backend = get_attn_backend_for_capability("self", attention_config=config)
    assert backend.get_name() == "SDPA"


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_reference_text_qkv_cuda_preserves_provider_and_loaded_partitions(single_rank, mocker, dtype, bias):
    layer, x, shards = _loaded_qkv(dtype, "cuda", bias=bias)
    original = layer.quant_method
    packed, _ = layer(x)
    replacement = qwen._ReferenceTextQKVMethod(original)
    assert replacement._gemm_impl is original._gemm_impl
    # Observe calls to the actual configured provider; do not substitute its computation.
    calls = mocker.Mock(wraps=replacement._gemm_impl)
    replacement._gemm_impl = calls
    layer.quant_method = replacement
    actual, _ = layer(x)

    assert all(call.args[0] is layer and call.args[1] is x for call in calls.call_args_list)
    if dtype == torch.bfloat16:
        assert [call.args[2].shape[0] for call in calls.call_args_list] == layer.output_partition_sizes
        independent = torch.cat([F.linear(x, weight, offset) for weight, offset in shards], dim=-1)
        # Separate and packed BF16 GEMMs can round differently; neither is an FP32 reference.
        torch.testing.assert_close(actual, independent, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(actual, packed, rtol=1e-2, atol=1e-2)
    else:
        assert calls.call_count == 1
        torch.testing.assert_close(actual, packed, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("reference_eager", [False, True])
def test_qwen_reference_gate_uses_resolved_sdpa(single_rank, reference_eager):
    config = OmniDiffusionConfig(
        dtype=torch.bfloat16,
        enforce_eager=reference_eager,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    with set_current_diffusion_config(config):
        attention = qwen.QwenImageCrossAttention(
            dim=32,
            num_heads=4,
            head_dim=8,
            added_kv_proj_dim=32,
            reference_eager=reference_eager,
        )

    assert attention.attn.attn_backend.get_name() == "SDPA"
    expected = reference_eager and current_omni_platform.is_cuda()
    assert attention.reference_precision is expected
    expected_method = qwen._ReferenceTextQKVMethod if expected else linear.UnquantizedLinearMethod
    assert type(attention.add_kv_proj.quant_method) is expected_method
    assert type(attention.to_qkv.quant_method) is linear.UnquantizedLinearMethod


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(
    "layered,dtype,eager,granularity,mi3xx,expected",
    [
        (True, torch.bfloat16, False, "regional", True, True),
        (True, torch.bfloat16, True, "regional", True, True),
        (False, torch.bfloat16, False, "regional", True, False),
        (True, torch.float16, False, "regional", True, False),
        (True, torch.bfloat16, False, "full", True, False),
        (True, torch.bfloat16, False, "regional", False, False),
    ],
)
def test_layered_reference_scope(single_rank, monkeypatch, layered, dtype, eager, granularity, mi3xx, expected):
    from vllm.platforms import rocm

    if not mi3xx:
        monkeypatch.setattr(rocm, "on_mi3xx", lambda: False)
    config = OmniDiffusionConfig(
        dtype=dtype,
        enforce_eager=eager,
        diffusion_compile_granularity=granularity,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    with set_current_diffusion_config(config):
        model = qwen.QwenImageTransformer2DModel(
            od_config=config,
            num_layers=1,
            num_attention_heads=4,
            attention_head_dim=8,
            joint_attention_dim=32,
            axes_dims_rope=(2, 2, 4),
            use_layer3d_rope=layered,
        )

    block = model.transformer_blocks[0]
    assert model.reference_precision is block.reference_precision is block.attn.reference_precision is expected
    assert model._repeated_blocks == ([] if expected else ["QwenImageTransformerBlock"])
    assert isinstance(model.txt_norm, qwen.DiffusersRMSNorm) is expected
    assert isinstance(block.attn.add_kv_proj.quant_method, qwen._ReferenceTextQKVMethod) is expected


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_layered_reference_rotates_both_streams(single_rank, mocker):
    config = OmniDiffusionConfig(
        dtype=torch.bfloat16,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    with set_current_diffusion_config(config):
        attention = qwen.QwenImageCrossAttention(
            dim=32, num_heads=4, head_dim=8, added_kv_proj_dim=32, reference_layered=True
        ).to(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(17)
    image, text = [torch.randn(1, length, 32, device="cuda", dtype=torch.bfloat16) for length in (11, 3)]
    image_freqs, text_freqs = [
        torch.polar(torch.ones(length, 4, device="cuda"), torch.randn(length, 4, device="cuda")) for length in (11, 3)
    ]
    img_qkv = torch.randn(1, 11, 96, device="cuda", dtype=torch.bfloat16)
    txt_qkv = torch.randn(1, 3, 96, device="cuda", dtype=torch.bfloat16)
    mocker.patch.object(attention.to_qkv, "forward", return_value=(img_qkv, None))
    mocker.patch.object(attention.add_kv_proj, "forward", return_value=(txt_qkv, None))
    capture = mocker.patch.object(attention.attn, "forward", side_effect=lambda q, k, v, metadata: v)
    mocker.patch.object(attention.to_out, "forward", side_effect=lambda x: x)
    mocker.patch.object(attention.to_add_out, "forward", side_effect=lambda x: x)
    attention(image, text, image_freqs, text_freqs)

    def rotate(x, norm, freqs):
        x = norm(x.unflatten(-1, (4, 8)))
        pairs = torch.view_as_complex(x.float().unflatten(-1, (4, 2)))
        return torch.view_as_real(pairs * freqs.unsqueeze(1)).flatten(-2).to(x.dtype)

    for i, (text_norm, image_norm) in enumerate(
        ((attention.norm_added_q, attention.norm_q), (attention.norm_added_k, attention.norm_k))
    ):
        txt = rotate(txt_qkv.chunk(3, -1)[i], text_norm, text_freqs)
        img = rotate(img_qkv.chunk(3, -1)[i], image_norm, image_freqs)
        assert torch.equal(capture.call_args.args[i], torch.cat((txt, img), dim=1))


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_layered_reference_requires_sdpa(single_rank, mocker):
    attention = mocker.patch.object(qwen, "Attention")
    attention.return_value.attn_backend.get_name.return_value = "FLASH_ATTN"
    layer = qwen.QwenImageCrossAttention(dim=32, num_heads=4, head_dim=8, added_kv_proj_dim=32, reference_layered=True)
    assert not layer.reference_precision
    assert type(layer.add_kv_proj.quant_method) is linear.UnquantizedLinearMethod
