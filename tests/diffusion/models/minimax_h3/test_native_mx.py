# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for delivery-driven native mixed MX loading."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

from vllm_omni.diffusion.models.minimax_h3 import native_mx

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _cp(desc):
    return SimpleNamespace(tensors=desc, description=desc, execution_mode="native_mx", diffusers_weights=True)


def test_delivery_bits_and_fused_mapping_are_preserved(monkeypatch):
    for mod in ("vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_world_size", lambda: 1)
    desc = {f"transformer_blocks.2.attn.to_{r}.weight": "W4A4_MXFP4_DUALSCALE" for r in "qkv"}
    desc |= {"transformer_blocks.2.ff.net.2.weight": "W8A8_MXFP8", "proj_in.weight": "FLOAT"}
    cfg = native_mx.H3NativeMXConfig.from_checkpoint(_cp(desc))
    assert cfg.targets == {"blocks.2.attn.qkv_proj": 4, "blocks.2.mlp.fc2": 8}
    for prefix, bits in (("blocks.2.attn.qkv_proj", 4), ("transformer.blocks.2.mlp.fc2", 8)):
        layer = ReplicatedLinear(64, 32, quant_config=cfg, prefix=prefix)
        assert isinstance(layer.quant_method, native_mx.NativeMXLinearMethod) and layer.quant_method.bits == bits
    assert isinstance(
        ReplicatedLinear(64, 32, quant_config=cfg, prefix="video_patch_proj").quant_method, UnquantizedLinearMethod
    )
    mixed = {
        "transformer_blocks.2.attn.to_q.weight": "W4A4_MXFP4_DUALSCALE",
        "transformer_blocks.2.attn.to_k.weight": "W8A8_MXFP8",
    }
    with pytest.raises(ValueError, match="must share one delivery scheme"):
        native_mx.H3NativeMXConfig.from_checkpoint(_cp(mixed))


@pytest.mark.parametrize("bits", [4, 8])
@torch.no_grad()
def test_lazy_loading_registers_runtime_scale_after_complete_weight(monkeypatch, bits):
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr("vllm_omni.diffusion.distributed.utils.get_local_device", lambda: torch.device("cpu"))
    calls = []
    q_ret = (torch.zeros(8, 32 if bits == 4 else 64, dtype=torch.uint8), torch.ones(8, 1, 2, dtype=torch.uint8))
    monkeypatch.setattr(native_mx, "quantize_mx_weight", lambda w, b, d: calls.append((w.clone(), b, d)) or q_ret)
    method, layer = native_mx.NativeMXLinearMethod(bits), nn.Module()
    method.create_weights(layer, 24, [8], 24, 8, torch.bfloat16, weight_loader=lambda p, w: p.copy_(w))
    assert layer.weight.device.type == "meta"
    weight = torch.arange(8 * 24, dtype=torch.bfloat16).reshape(8, 24)
    layer.weight.weight_loader(layer.weight, weight)
    assert len(calls) == 1 and calls[0][1] == bits
    torch.testing.assert_close(calls[0][0], weight)
    assert layer.weight.dtype == layer.weight_scale.dtype == torch.uint8
    assert layer.weight.device.type == layer.weight_scale.device.type == "cpu"
    method.process_weights_after_loading(layer)
    assert len(calls) == 1


def test_native_kernel_guards_and_target_validation(monkeypatch):
    w, s = torch.zeros(3, 64, dtype=torch.uint8), torch.zeros(3, 1, 2, dtype=torch.uint8)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    for dtype in (torch.uint8, torch.int32):
        with pytest.raises(ValueError, match="activations must be FP16, BF16, or FP32"):
            native_mx.native_mx_linear(torch.ones(2, 64, dtype=dtype), w, s, 8, None)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    with pytest.raises(ValueError, match="same NPU"):
        native_mx.native_mx_linear(torch.ones(2, 64), w, s, 8, None)

    assert torch.float32 in native_mx.H3NativeMXConfig({}).get_supported_act_dtypes()
    model, cfg = nn.Module(), native_mx.H3NativeMXConfig({"a": 4, "b": 8})
    model.a, model.b, model.c = nn.Module(), nn.Module(), nn.Module()
    model.a.quant_method, model.b.quant_method = native_mx.NativeMXLinearMethod(4), native_mx.NativeMXLinearMethod(8)
    cfg.validate_model_targets(model)
    with pytest.raises(ValueError, match=r"'a': \(8, 4\)"):
        native_mx.H3NativeMXConfig({"a": 8, "b": 8}).validate_model_targets(model)
    delattr(model.a, "quant_method")
    with pytest.raises(ValueError, match=r"'a': \(4, None\)"):
        cfg.validate_model_targets(model)

    def no_q(*_a, **_kw):
        pytest.fail("must not quantize non-finite")

    fake_npu = SimpleNamespace(
        float8_e4m3fn=torch.float8_e4m3fn, float4_e2m1fn_x2=torch.uint8, npu_dynamic_mx_quant=no_q
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    monkeypatch.setattr(native_mx, "require_native_mx_device", lambda _d=None: None)
    ovf = torch.full((2, 32), float(torch.finfo(torch.float32).max))
    with pytest.raises(ValueError, match="remain finite after BF16 staging"):
        native_mx.quantize_mx_weight(ovf, 8, SimpleNamespace(type="npu", index=0))
    vae_m = nn.Module()
    vae_m.proj = nn.Linear(32, 2, bias=False)
    vae_m.proj.weight.data.copy_(ovf)
    with pytest.raises(ValueError, match=r"proj: native MX weight must remain finite after BF16 staging"):
        native_mx.install_native_mx_vae(vae_m, _cp({"proj.weight": "W8A8_MXFP8"}), SimpleNamespace(type="npu", index=0))


@pytest.fixture
def fake_native_gemm(monkeypatch):
    dense_weights, calls = {}, []

    def quantize(weight, bits, _device):
        padded_k = (weight.shape[1] + 63) // 64 * 64
        width = padded_k // 2 if bits == 4 else padded_k
        packed = torch.arange(weight.shape[0] * width).to(torch.uint8).reshape(weight.shape[0], width)
        dense_weights[packed.data_ptr()] = weight.detach().clone()
        return packed, torch.full((weight.shape[0], padded_k // 64, 2), 127, dtype=torch.uint8)

    def gemm(x, weight, scale, bits, bias):
        assert x.dtype in (torch.float16, torch.bfloat16, torch.float32) and weight.dtype == scale.dtype == torch.uint8
        calls.append((x.detach().clone(), bits, bias))
        return nn.functional.linear(
            x, dense_weights[weight.data_ptr()].to(x.dtype), None if bias is None else bias.to(x.dtype)
        )

    monkeypatch.setattr(native_mx, "quantize_mx_weight", quantize)
    monkeypatch.setattr(native_mx, "native_mx_linear", gemm)
    return calls


def _linear_with_module_dtype(linear, tensor, out_dtype=None):
    output = linear(tensor.to(getattr(getattr(linear, "weight", None), "dtype", tensor.dtype)))
    return output if out_dtype is None else output.to(out_dtype)


class _VideoDtypeBoundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedder, self.norm, self.proj_out = nn.Linear(5, 8), nn.LayerNorm(8), nn.Linear(8, 5)

    def forward(self, x):
        return _linear_with_module_dtype(
            self.proj_out, self.norm(_linear_with_module_dtype(self.x_embedder, x, x.dtype)), x.dtype
        )


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.no_grad()
def test_video_vae_dtype_boundary_and_byte_persistence(fake_native_gemm, bits, dtype):
    original_helper = _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"]
    torch.manual_seed(7)
    model = _VideoDtypeBoundary().to(dtype=dtype)
    x = torch.tensor([[[-1.75, -0.5, 0.25, 0.75, 1.5]]], dtype=dtype)
    expected = model(x)
    scheme = "W4A4_MXFP4_DUALSCALE" if bits == 4 else "W8A8_MXFP8"
    assert (
        native_mx.install_native_mx_vae(
            model, _cp({"x_embedder.weight": scheme, "proj_out.weight": scheme}), torch.device("cpu")
        )
        == 2
    )
    assert _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"] is original_helper
    assert not hasattr(model.x_embedder, "weight")
    w0, s0 = model.x_embedder.packed_weight.clone(), model.x_embedder.weight_scale.clone()
    model.to(dtype=torch.float32).to(dtype=dtype)
    assert model.x_embedder.packed_weight.dtype == model.x_embedder.weight_scale.dtype == torch.uint8
    torch.testing.assert_close(model.x_embedder.packed_weight, w0, rtol=0, atol=0)
    torch.testing.assert_close(model.x_embedder.weight_scale, s0, rtol=0, atol=0)
    actual = model(x)
    assert len(fake_native_gemm) == 2 and actual.dtype == dtype
    torch.testing.assert_close(fake_native_gemm[0][0], x, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected)


class _AudioCausalAttention(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads):
        super().__init__()
        self.in_dim, self.out_dim, self.num_heads = in_dim, out_dim, num_heads
        w = max(in_dim, out_dim)
        self.head_dim, self.qkv, self.proj = (
            w // num_heads,
            nn.Linear(in_dim, w * 3, bias=False),
            nn.Linear(out_dim, out_dim),
        )
        self.q_bias, self.v_bias = nn.Parameter(torch.randn(w)), nn.Parameter(torch.randn(w))
        self.register_buffer("zero_k_bias", torch.zeros(w))

    def forward(self, x):
        b, s, _ = x.shape
        qkv = nn.functional.linear(x, self.qkv.weight, torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)))
        q, k, v = qkv.reshape(b, s, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        x = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.in_dim > self.out_dim:
            x = torch.mean(x, dim=1)
            x = (
                nn.functional.adaptive_avg_pool1d(x, self.out_dim)
                if self.in_dim // self.num_heads != self.out_dim
                else x
            )
        else:
            x = x.transpose(1, 2).reshape(b, s, -1)
        return self.proj(x)


@torch.no_grad()
def test_stock_and_native_mx_vaes_coexist_without_global_mutation(fake_native_gemm):
    original_helper = _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"]
    torch.manual_seed(11)
    stock_video, mx_video = _VideoDtypeBoundary(), _VideoDtypeBoundary()
    stock_video.x_embedder.to(dtype=torch.float16)
    stock_video.proj_out.to(dtype=torch.float16)
    stock_audio, mx_audio = _AudioCausalAttention(4, 4, 2), _AudioCausalAttention(4, 4, 2)
    x_vid, x_aud = torch.randn(1, 2, 5, dtype=torch.float32), torch.randn(2, 5, 4, dtype=torch.float32)
    expected_stock_video, expected_mx_video = stock_video(x_vid), mx_video(x_vid)
    expected_stock_audio, expected_mx_audio = stock_audio(x_aud), mx_audio(x_aud)

    native_mx.install_native_mx_vae(
        mx_video, _cp({"x_embedder.weight": "W8A8_MXFP8", "proj_out.weight": "W8A8_MXFP8"}), torch.device("cpu")
    )
    native_mx.install_native_mx_vae(
        mx_audio, _cp({"qkv.weight": "W4A4_MXFP4", "proj.weight": "W4A4_MXFP4"}), torch.device("cpu")
    )
    assert _VideoDtypeBoundary.forward.__globals__["_linear_with_module_dtype"] is original_helper
    assert "forward" not in stock_audio.__dict__ and "forward" in mx_audio.__dict__

    torch.testing.assert_close(stock_video(x_vid), expected_stock_video, rtol=0, atol=0)
    torch.testing.assert_close(stock_audio(x_aud), expected_stock_audio, rtol=0, atol=0)
    assert len(fake_native_gemm) == 0

    torch.testing.assert_close(mx_video(x_vid), expected_mx_video)
    torch.testing.assert_close(mx_audio(x_aud), expected_mx_audio, rtol=1e-5, atol=1e-6)
    assert len(fake_native_gemm) == 4


@pytest.mark.parametrize("dims", [(8, 4, 2), (8, 2, 2), (4, 8, 2), (4, 4, 2)])
@pytest.mark.parametrize("bits", [4, 8])
@torch.no_grad()
def test_audio_vae_qkv_and_contract_guard(fake_native_gemm, dims, bits):
    torch.manual_seed(19)
    model, x = _AudioCausalAttention(*dims), torch.randn(2, 5, dims[0])
    expected = model(x)
    scheme = "W4A4_MXFP4_DUALSCALE" if bits == 4 else "W8A8_MXFP8"
    assert (
        native_mx.install_native_mx_vae(model, _cp({"qkv.weight": scheme, "proj.weight": scheme}), torch.device("cpu"))
        == 2
    )
    actual = model(x)
    assert len(fake_native_gemm) == 2 and fake_native_gemm[0][2] is None and actual.shape == (2, 5, dims[1])
    torch.testing.assert_close(fake_native_gemm[0][0], x, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    if dims == (4, 8, 2) and bits == 8:
        bad = _AudioCausalAttention(4, 8, 2)
        bad.qkv.bias = nn.Parameter(torch.ones(24))
        with pytest.raises(ValueError, match="bias-free QKV"):
            native_mx.install_native_mx_vae(bad, _cp({"qkv.weight": "W8A8_MXFP8"}), torch.device("cpu"))


def test_text_encoder_native_mx_config_fuses_layers_50_and_supports_mixed_w4a8_w8a8(monkeypatch):
    for mod in ("vllm.model_executor.layers.linear", "vllm.model_executor.parameter"):
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{mod}.get_tensor_model_parallel_world_size", lambda: 1)

    desc = {
        "model.visual.blocks.0.attn.qkv.weight": "FLOAT",
        "model.language_model.embed_tokens.weight": "FLOAT",
        "model.language_model.layers.0.self_attn.q_proj.weight": "W4A8_MXFP",
        "model.language_model.layers.0.self_attn.k_proj.weight": "W4A8_MXFP",
        "model.language_model.layers.0.self_attn.v_proj.weight": "W4A8_MXFP",
        "model.language_model.layers.0.self_attn.o_proj.weight": "W4A8_MXFP4",
        "model.language_model.layers.0.mlp.gate_proj.weight": "W4A8_MXFP",
        "model.language_model.layers.0.mlp.up_proj.weight": "W4A8_MXFP",
        "model.language_model.layers.0.mlp.down_proj.weight": "W8A8_MXFP8",
        "model.language_model.layers.0.mlp.down_proj.mul_scale": "FLOAT",
        "model.language_model.layers.50.mlp.down_proj.weight": "W4A8_MXFP",
    }
    config = native_mx.H3TextEncoderNativeMXConfig.from_checkpoint(_cp(desc))
    assert config.get_name() == "h3_text_encoder_native_mx"
    assert config.targets == {
        "text_model.layers.0.self_attn.qkv_proj": (4, 8),
        "text_model.layers.0.self_attn.o_proj": (4, 8),
        "text_model.layers.0.mlp.gate_up_proj": (4, 8),
        "text_model.layers.0.mlp.down_proj": (8, 8),
    }
    assert config.mul_scale_targets == {"text_model.layers.0.mlp.down_proj"}

    down = ReplicatedLinear(64, 32, quant_config=config, prefix="text_encoder.text_model.layers.0.mlp.down_proj")
    assert isinstance(down.quant_method, native_mx.NativeMXLinearMethod)
    assert (down.quant_method.bits, down.quant_method.act_bits) == (8, 8)
    assert hasattr(down, "mul_scale")

    qkv = ReplicatedLinear(64, 96, quant_config=config, prefix="text_encoder.text_model.layers.0.self_attn.qkv_proj")
    assert isinstance(qkv.quant_method, native_mx.NativeMXLinearMethod)
    assert (qkv.quant_method.bits, qkv.quant_method.act_bits) == (4, 8)
    assert not hasattr(qkv, "mul_scale")

    model = nn.Module()
    model.text_model = nn.Module()
    model.text_model.layers = nn.ModuleList([nn.Module()])
    model.text_model.layers[0].self_attn = nn.Module()
    model.text_model.layers[0].self_attn.qkv_proj = qkv
    model.text_model.layers[0].self_attn.o_proj = ReplicatedLinear(
        64, 64, quant_config=config, prefix="text_encoder.text_model.layers.0.self_attn.o_proj"
    )
    model.text_model.layers[0].mlp = nn.Module()
    model.text_model.layers[0].mlp.gate_up_proj = ReplicatedLinear(
        64, 64, quant_config=config, prefix="text_encoder.text_model.layers.0.mlp.gate_up_proj"
    )
    model.text_model.layers[0].mlp.down_proj = down
    config.validate_model_targets(model)

    bad_desc = {
        "model.language_model.layers.0.self_attn.q_proj.weight": "W4A8_MXFP",
        "model.language_model.layers.0.self_attn.k_proj.weight": "W8A8_MXFP8",
        "model.language_model.layers.0.self_attn.v_proj.weight": "W4A8_MXFP",
    }
    with pytest.raises(ValueError, match="must share one delivery scheme"):
        native_mx.H3TextEncoderNativeMXConfig.from_checkpoint(_cp(bad_desc))
    with pytest.raises(ValueError, match="incompatible delivery format"):
        native_mx.H3NativeMXConfig.from_checkpoint(_cp({"proj_in.weight": "W4A8_MXFP"}))
    with pytest.raises(ValueError, match="incompatible delivery format"):
        native_mx.install_native_mx_vae(nn.Module(), _cp({"proj.weight": "W4A8_MXFP"}), torch.device("cpu"))


def test_native_mx_linear_method_passes_act_bits_and_tp_mul_scale(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 2)
    method = native_mx.NativeMXLinearMethod(4, act_bits=8, has_mul_scale=True)
    layer = nn.Module()
    layer._tp_rank, layer._tp_size = 1, 2
    method.create_weights(layer, 32, [16], 64, 16, torch.bfloat16, weight_loader=lambda p, w: p.copy_(w))
    full_scale = torch.arange(64, dtype=torch.float32)
    layer.mul_scale.weight_loader(layer.mul_scale, full_scale)
    torch.testing.assert_close(layer.mul_scale.data, full_scale[32:])
    with pytest.raises(ValueError, match="must be 1D"):
        layer.mul_scale.weight_loader(layer.mul_scale, torch.ones(2, 32))
    with pytest.raises(ValueError, match="does not match input partition"):
        layer.mul_scale.weight_loader(layer.mul_scale, torch.ones(48))

    fused = nn.Module()
    fused._tp_rank, fused._tp_size = 0, 2
    method.create_weights(fused, 32, [16, 16], 32, 32, torch.bfloat16, weight_loader=lambda p, w: p.copy_(w))
    fused_scale = torch.linspace(0.5, 1.5, 32, dtype=torch.float32)
    fused.mul_scale.weight_loader(fused.mul_scale, fused_scale, "q")
    fused.mul_scale.weight_loader(fused.mul_scale, fused_scale.clone(), "k")
    with pytest.raises(ValueError, match="must share identical mul_scale"):
        fused.mul_scale.weight_loader(fused.mul_scale, fused_scale + 0.1, "v")

    enc = object.__new__(MiniMaxH3Qwen3VLEncoder)
    assert enc._map_weight_name("model.language_model.layers.0.self_attn.q_proj.mul_scale") == (
        "text_model.layers.0.self_attn.qkv_proj.mul_scale",
        "q",
    )
    assert enc._map_weight_name("model.language_model.layers.0.mlp.up_proj.mul_scale") == (
        "text_model.layers.0.mlp.gate_up_proj.mul_scale",
        1,
    )

    calls = []

    def fake_linear(x, weight, scale, bits, bias, *, act_bits=None, mul_scale=None):
        calls.append((bits, act_bits, mul_scale))
        return torch.zeros(x.shape[0], 16, dtype=x.dtype)

    monkeypatch.setattr(native_mx, "native_mx_linear", fake_linear)
    layer.input_size_per_partition = 32
    layer.weight = nn.Parameter(torch.zeros(16, 16, dtype=torch.uint8), requires_grad=False)
    layer.weight_scale = nn.Parameter(torch.zeros(16, 1, dtype=torch.uint8), requires_grad=False)
    method.apply(layer, torch.ones(2, 32, dtype=torch.bfloat16))
    assert len(calls) == 1
    assert calls[0][:2] == (4, 8)
    assert calls[0][2] is layer.mul_scale
