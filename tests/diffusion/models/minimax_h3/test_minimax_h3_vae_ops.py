# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

# The dispatch and install contract runs on any GPU. The bit-exact cases compare
# the H3 VAE operator set, which only has a CUDA implementation.
_ANY_GPU = {"cuda": ["L4", "H100", "B200"], "rocm": "MI325"}
_CUDA_OPERATORS = {"cuda": ["L4", "H100", "B200"]}


def _selected_operators():
    from vllm_omni.diffusion.models.minimax_h3.ops.vae.dispatch import (
        resolve_h3_vae_operators,
    )

    if not current_omni_platform.is_available():
        pytest.skip("No accelerator is available")
    device = current_omni_platform.get_torch_device()
    operators = resolve_h3_vae_operators(device)
    if operators is None:
        pytest.skip("No H3 VAE operator implementation is registered for this target")
    return device, operators


def _operator_set(*, supports=lambda _device: True):
    from vllm_omni.diffusion.models.minimax_h3.ops.vae.dispatch import H3VAEOperatorSet

    return H3VAEOperatorSet(
        supports=supports,
        qk_norm_rope=lambda *_args: None,
        scaled_residual=lambda *_args: None,
    )


def _qk_reference(x, cos, sin):
    normalized = F.rms_norm(x.float(), (64,), None, 1e-5).to(x.dtype)
    rotary = normalized[..., :48]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return torch.cat(
        (rotary * cos + rotated * sin, normalized[..., 48:]),
        dim=-1,
    )


def apply_rotary_pos_emb(x, rotary):
    cos, sin = rotary
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


def _vit_norm_input(_module, hidden_states):
    return hidden_states.float()


def _same_dtype_norm_input(_module, hidden_states):
    return hidden_states


def _failing_norm_input(_module, _hidden_states):
    raise RuntimeError("unsupported remote normalization semantics")


@hardware_test(res=_CUDA_OPERATORS, num_cards=1)
@pytest.mark.parametrize(("batch", "sequence"), [(1, 1), (1, 195), (2, 1797)])
def test_h3_vae_qk_norm_rope_is_bit_exact(batch, sequence):
    device, operators = _selected_operators()

    torch.manual_seed(17)
    qkv = torch.randn(
        batch,
        sequence,
        32,
        192,
        device=device,
        dtype=torch.float16,
    )
    q, k, _ = qkv.chunk(3, dim=-1)
    cos = torch.randn(batch, sequence, 1, 48, device=device, dtype=torch.float16)
    sin = torch.randn_like(cos)

    expected_q = _qk_reference(q, cos, sin)
    expected_k = _qk_reference(k, cos, sin)
    with torch.inference_mode():
        actual = operators.qk_norm_rope(q, k, (cos, sin), 1e-5)

    assert actual is not None
    actual_q, actual_k = actual
    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_k, expected_k)


@hardware_test(res=_CUDA_OPERATORS, num_cards=1)
@pytest.mark.parametrize("heads", [7, 12])
@pytest.mark.parametrize("scale", [1e-3, 1e2])
def test_h3_vae_qk_norm_rope_edge_heads_and_scales_is_bit_exact(heads, scale):
    device, operators = _selected_operators()

    torch.manual_seed(23)
    qkv = (torch.randn(1, 64, heads, 192, device=device, dtype=torch.float32) * scale).to(torch.float16)
    q, k, _ = qkv.chunk(3, dim=-1)
    cos = torch.randn(1, 64, 1, 48, device=device, dtype=torch.float16)
    sin = torch.randn_like(cos)

    expected_q = _qk_reference(q, cos, sin)
    expected_k = _qk_reference(k, cos, sin)
    with torch.inference_mode():
        actual = operators.qk_norm_rope(q, k, (cos, sin), 1e-5)

    assert actual is not None
    actual_q, actual_k = actual
    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_k, expected_k)


@hardware_test(res=_CUDA_OPERATORS, num_cards=1)
def test_h3_vae_qk_norm_rope_signed_zero_bit_patterns():
    device, operators = _selected_operators()

    qkv = torch.zeros(1, 4, 8, 192, device=device, dtype=torch.float16)
    neg_zero = torch.tensor(-0.0, device=device, dtype=torch.float16)
    qkv[0, 1] = neg_zero
    qkv[0, 2, :, 1::2] = neg_zero
    qkv[0, 3, :, 0::4] = 1.5
    qkv[0, 3, :, 1::4] = neg_zero
    qkv[0, 3, :, 2::4] = -2.25
    qkv[0, 3, :, 3::4] = 0.0
    q, k, _ = qkv.chunk(3, dim=-1)
    cos = torch.ones(1, 4, 1, 48, device=device, dtype=torch.float16)
    sin = torch.zeros(1, 4, 1, 48, device=device, dtype=torch.float16)
    sin[0, 1] = neg_zero
    sin[0, 2, :, 1::2] = neg_zero
    cos[0, 3, :, 0::2] = 0.5
    sin[0, 3, :, 1::2] = -0.5

    expected_q = _qk_reference(q, cos, sin)
    expected_k = _qk_reference(k, cos, sin)
    with torch.inference_mode():
        actual = operators.qk_norm_rope(q, k, (cos, sin), 1e-5)

    assert actual is not None
    actual_q, actual_k = actual
    assert torch.equal(actual_q.contiguous().view(torch.int16), expected_q.contiguous().view(torch.int16))
    assert torch.equal(actual_k.contiguous().view(torch.int16), expected_k.contiguous().view(torch.int16))
    assert torch.equal(
        actual_q[..., 48:].contiguous().view(torch.int16),
        expected_q[..., 48:].contiguous().view(torch.int16),
    )
    assert torch.equal(
        actual_k[..., 48:].contiguous().view(torch.int16),
        expected_k[..., 48:].contiguous().view(torch.int16),
    )


@hardware_test(res=_CUDA_OPERATORS, num_cards=1)
def test_h3_vae_scaled_residual_is_bit_exact():
    device, operators = _selected_operators()

    torch.manual_seed(29)
    residual = torch.randn(195, 2048, device=device, dtype=torch.float32)
    branch = torch.randn(195, 2048, device=device, dtype=torch.float16)
    scale = torch.randn(2048, device=device, dtype=torch.float32)
    expected = residual + branch * scale

    with torch.inference_mode():
        actual = operators.scaled_residual(residual, branch, scale)

    assert actual is not None
    assert torch.equal(actual, expected)


@hardware_test(res=_ANY_GPU, num_cards=1)
def test_h3_vae_exact_ops_reject_unsupported_inputs():
    from vllm_omni.diffusion.models.minimax_h3.ops.vae.qk_norm_rope import (
        try_qk_norm_rope_exact,
    )
    from vllm_omni.diffusion.models.minimax_h3.ops.vae.scaled_residual import try_scaled_residual_exact

    q = torch.randn(1, 2, 32, 64, dtype=torch.float32)
    cos = torch.randn(1, 2, 1, 48, dtype=torch.float32)
    residual = torch.randn(2, 2048)
    branch = torch.randn(2, 2048, dtype=torch.float16)
    scale = torch.randn(2048)
    with torch.inference_mode():
        assert try_qk_norm_rope_exact(q, q, (cos, cos), 1e-5) is None
        assert try_scaled_residual_exact(residual, branch, scale) is None


def _make_decoder():
    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_qkv = nn.Linear(8, 24)
            self.to_out = nn.Linear(8, 8)
            self.norm_q = nn.RMSNorm(8, elementwise_affine=False)
            self.norm_k = nn.RMSNorm(8, elementwise_affine=False)
            self.spatial_parallel = False
            self.dim_head = 8

        def perform_attention(self, query, _key, _value, _pack_info):
            return query

        def forward(self, hidden_states, rotary_pos_emb=None, pack_info=None):
            b, s, _ = hidden_states.shape
            q, k, v = self.to_qkv(hidden_states).view(b, s, -1, 3 * self.dim_head).chunk(3, dim=-1)
            q = self.norm_q(_vit_norm_input(self.norm_q, q)).to(q.dtype)
            k = self.norm_k(_vit_norm_input(self.norm_k, k)).to(k.dtype)
            if rotary_pos_emb is not None:
                q = apply_rotary_pos_emb(q, rotary_pos_emb)
                k = apply_rotary_pos_emb(k, rotary_pos_emb)
            attended = self.perform_attention(q, k, v, pack_info)
            return self.to_out(attended.reshape(b, s, -1))

    class FeedForward(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Linear(8, 32)
            self.w2 = nn.Linear(16, 8)
            self.use_gated = True
            self.act_fn = nn.SiLU()
            self._compile_forward_enabled = False
            self._compile_forward_fatal = False
            self._compiled_forward = None

        def forward(self, hidden_states):
            hidden_states = self.w1(hidden_states)
            gate, hidden_states = hidden_states.chunk(2, dim=-1)
            return self.w2(self.act_fn(gate) * hidden_states)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attention()
            self.ff = FeedForward()
            self.norm1 = nn.RMSNorm(8)
            self.norm2 = nn.RMSNorm(8)
            self.scale1 = nn.Parameter(torch.zeros(8))
            self.scale2 = nn.Parameter(torch.zeros(8))
            self.use_scale = True

        def forward(self, hidden_states, rotary_pos_emb=None, pack_info=None):
            return hidden_states

    decoder = nn.Module()
    decoder.transformer_blocks = nn.ModuleList([Block(), Block()])
    decoder.proj_out = nn.Linear(8, 8)
    return decoder


@hardware_test(res=_ANY_GPU, num_cards=1)
def test_video_vae_installs_exact_optimizations(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = torch.nn.Module()

    class FakeRemote(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeModel()

    monkeypatch.setattr(
        vae_module,
        "_load_component_config",
        lambda _path: {
            "latent_channels": 1,
            "latents_mean": [0.0],
            "latents_std": [1.0],
        },
    )
    monkeypatch.setattr(
        vae_module,
        "_load_remote_component",
        lambda _path, _config, **_kwargs: FakeRemote(),
    )
    install = Mock(return_value=True)
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", install)
    monkeypatch.setattr(vae_module, "PinnedModuleStager", Mock())

    video_vae = vae_module.MiniMaxH3VideoVAE(
        "unused",
        device=torch.device("cuda"),
        load_device=torch.device("cpu"),
    )

    install.assert_called_once_with(
        video_vae.model.decoder,
        device=torch.device("cuda"),
    )


@hardware_test(res=_ANY_GPU, num_cards=1)
def test_h3_vae_install_precasts_only_block_linears(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    operators = _operator_set()
    monkeypatch.setattr(vae_ops, "resolve_h3_vae_operators", lambda _device: operators)
    decoder = _make_decoder()

    assert vae_ops.install_h3_vae_optimizations(
        decoder,
        device=torch.device("meta"),
    )

    for block in decoder.transformer_blocks:
        assert block.attn.to_qkv.weight.dtype == torch.float16
        assert block.attn.to_out.weight.dtype == torch.float16
        assert block.ff.w1.weight.dtype == torch.float16
        assert block.ff.w2.weight.dtype == torch.float16
        assert block.forward.__func__.__name__ == "_optimized_transformer_block"
        assert block.attn.forward.__func__.__name__ == "_optimized_attention"
        assert block.ff.forward.__func__.__name__ == "_optimized_feed_forward"
        assert block._omni_scaled_residual is operators.scaled_residual
    assert decoder.proj_out.weight.dtype == torch.float32

    # Repeated installation is idempotent.
    assert vae_ops.install_h3_vae_optimizations(
        decoder,
        device=torch.device("meta"),
    )


@hardware_test(res=_ANY_GPU, num_cards=1)
@pytest.mark.parametrize("k_eps", [None, torch.finfo(torch.float32).eps])
def test_shared_attention_reuses_projection_on_fallback(k_eps):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    attn = _make_decoder().transformer_blocks[0].attn.eval()
    attn.norm_k.eps = k_eps
    hidden = torch.randn(2, 5, 8)
    rotary = (torch.randn(1, 5, 1, 8), torch.randn(1, 5, 1, 8))
    metadata = {"tile": 1}
    prepare = Mock(return_value=None)
    attention = Mock(wraps=attn.perform_attention)
    attn.perform_attention = attention
    with torch.inference_mode():
        expected = attn(hidden, rotary, metadata)
        expected_qkv = attention.call_args.args[:3]
        vae_ops._install_attention(attn, prepare)
        projected = Mock(return_value=None)
        handle = attn.to_qkv.register_forward_hook(projected)
        try:
            actual = attn(hidden, rotary, metadata)
        finally:
            handle.remove()
    prepare.assert_called_once()
    assert prepare.call_args.kwargs["eps"] == torch.finfo(torch.float32).eps
    projected.assert_called_once()
    assert attention.call_args.args[-1] is metadata
    torch.testing.assert_close(attention.call_args.args[:3], expected_qkv, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@hardware_test(res=_ANY_GPU, num_cards=1)
@pytest.mark.parametrize("q_eps,k_eps", [(1e-6, 1e-5), (0.0, None)])
def test_mismatched_norm_eps_keeps_checkpoint_attention(q_eps, k_eps):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    attn = _make_decoder().transformer_blocks[0].attn
    attn.norm_q.eps = q_eps
    attn.norm_k.eps = k_eps
    original = attn.forward
    vae_ops._install_attention(attn, Mock())
    assert attn.forward == original


@hardware_test(res=_ANY_GPU, num_cards=1)
def test_spatial_parallel_keeps_checkpoint_attention():
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    attn = _make_decoder().transformer_blocks[0].attn
    attn.spatial_parallel = True
    original = attn.forward
    vae_ops._install_attention(attn, Mock())
    assert attn.forward == original


@hardware_test(res=_ANY_GPU, num_cards=1)
def test_h3_vae_install_accepts_remote_integer_parallel_flag(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    monkeypatch.setattr(
        vae_ops,
        "resolve_h3_vae_operators",
        lambda _device: _operator_set(),
    )
    decoder = _make_decoder()
    for block in decoder.transformer_blocks:
        # The official checkpoint loads this JSON boolean-like field as int 0.
        block.attn.spatial_parallel = 0

    assert vae_ops.install_h3_vae_optimizations(
        decoder,
        device=torch.device("meta"),
    )
    assert getattr(decoder, "_omni_h3_vae_optimizations_installed", False)


@hardware_test(res=_CUDA_OPERATORS, num_cards=1)
def test_h3_vae_swiglu_uses_post_linear_fp16_output(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    device, operators = _selected_operators()
    monkeypatch.setattr(vae_ops, "resolve_h3_vae_operators", lambda _device: operators)
    decoder = _make_decoder().to(device)
    feed_forward = decoder.transformer_blocks[0].ff
    reference_forward = type(feed_forward).forward
    assert vae_ops.install_h3_vae_optimizations(
        decoder,
        device=device,
    )

    hidden_states = torch.randn(4, 8, device=device, dtype=torch.float32)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        expected = reference_forward(feed_forward, hidden_states)
        actual = feed_forward(hidden_states)

    assert expected.dtype == torch.float16
    assert torch.equal(actual, expected)


@hardware_test(res=_ANY_GPU, num_cards=1)
def test_h3_vae_install_leaves_unsupported_target_untouched(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    monkeypatch.setattr(vae_ops, "resolve_h3_vae_operators", lambda _device: None)
    decoder = _make_decoder()

    assert not vae_ops.install_h3_vae_optimizations(
        decoder,
        device=torch.device("meta"),
    )
    assert not hasattr(decoder, "_omni_h3_vae_optimizations_installed")
    for block in decoder.transformer_blocks:
        assert block.attn.to_qkv.weight.dtype == torch.float32
        assert block.ff.w1.weight.dtype == torch.float32
        assert block.forward.__func__.__name__ == "forward"
        assert block.attn.forward.__func__.__name__ == "forward"


@hardware_test(res=_ANY_GPU, num_cards=1)
@pytest.mark.parametrize("norm_input", [None, _same_dtype_norm_input, _failing_norm_input])
def test_h3_vae_install_requires_fp32_attention_norm_semantics(monkeypatch, norm_input):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    monkeypatch.setattr(
        vae_ops,
        "resolve_h3_vae_operators",
        lambda _device: _operator_set(),
    )
    decoder = _make_decoder()
    forward_globals = type(decoder.transformer_blocks[0].attn).forward.__globals__
    monkeypatch.setitem(forward_globals, "_vit_norm_input", norm_input)

    assert not vae_ops.install_h3_vae_optimizations(
        decoder,
        device=torch.device("meta"),
    )
    assert not hasattr(decoder, "_omni_h3_vae_optimizations_installed")
    assert decoder.transformer_blocks[0].attn.to_qkv.weight.dtype == torch.float32


@hardware_test(res=_ANY_GPU, num_cards=1)
@pytest.mark.parametrize(
    "break_contract",
    [
        lambda block: delattr(block.attn, "spatial_parallel"),
        lambda block: setattr(block.attn, "spatial_parallel", 2),
        lambda block: setattr(block.attn, "perform_attention", None),
        lambda block: setattr(block, "scale1", nn.Parameter(torch.zeros(7))),
        lambda block: setattr(block.ff, "_compile_forward_enabled", True),
    ],
)
def test_h3_vae_install_rejects_incompatible_remote_contract(monkeypatch, break_contract):
    from vllm_omni.diffusion.models.minimax_h3.ops import vae as vae_ops

    monkeypatch.setattr(
        vae_ops,
        "resolve_h3_vae_operators",
        lambda _device: _operator_set(),
    )
    decoder = _make_decoder()
    break_contract(decoder.transformer_blocks[0])

    assert not vae_ops.install_h3_vae_optimizations(
        decoder,
        device=torch.device("meta"),
    )
    assert decoder.transformer_blocks[0].attn.to_qkv.weight.dtype == torch.float32


@hardware_test(res=_ANY_GPU, num_cards=1)
def test_h3_vae_dispatch_is_extended_by_adding_an_operator_set(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops.vae import dispatch

    first = _operator_set(supports=lambda _device: False)
    added = _operator_set(supports=lambda device: device.type == "meta")
    monkeypatch.setattr(dispatch, "H3_VAE_OPERATOR_TABLE", (first, added))

    assert dispatch.resolve_h3_vae_operators(torch.device("meta")) is added
    assert dispatch.resolve_h3_vae_operators(torch.device("cpu")) is None


@hardware_test(res=_CUDA_OPERATORS, num_cards=1)
@pytest.mark.nvidia_only
def test_h3_vae_dispatch_selects_supported_cuda_capabilities(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops.vae import dispatch

    platform = Mock()
    platform.is_cuda.return_value = True
    platform.is_available.return_value = True
    monkeypatch.setattr(dispatch, "HAS_TRITON", True)
    monkeypatch.setattr(dispatch, "current_omni_platform", platform)

    for capability in (89, 90, 100, 103, 120):
        platform.get_device_capability.return_value.to_int.return_value = capability
        assert dispatch.resolve_h3_vae_operators(torch.device("cuda:0")) is not None

    for capability in (80, 101, 110, 121):
        platform.get_device_capability.return_value.to_int.return_value = capability
        assert dispatch.resolve_h3_vae_operators(torch.device("cuda:0")) is None
