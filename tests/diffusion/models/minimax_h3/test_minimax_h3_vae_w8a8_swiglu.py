# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _adapter():
    from vllm_omni.diffusion.models.minimax_h3 import vae_w8a8_swiglu

    return vae_w8a8_swiglu


def _decoder():
    decoder = nn.Module()
    block = nn.Module()
    block.ff = nn.Module()
    block.ff.use_gated = True
    block.ff.act_fn = nn.SiLU()
    block.ff.w1 = nn.Linear(32, 64)
    block.ff.w2 = nn.Linear(32, 32)
    decoder.transformer_blocks = nn.ModuleList([block])
    return decoder


@pytest.fixture
def native(monkeypatch):
    module = ModuleType("mindiesd")
    layers = ModuleType("mindiesd.layers")
    monkeypatch.setattr(layers, "_custom_ops", ModuleType("mindiesd.layers._custom_ops"), raising=False)
    monkeypatch.setitem(sys.modules, "mindiesd", module)
    monkeypatch.setitem(sys.modules, "mindiesd.layers", layers)
    monkeypatch.setattr(torch.ops.mindiesd, "eagle_quant_batch_matmul_swiglu_vae", lambda *a, **k: None, raising=False)


def test_install_only_replaces_gated_expansion(native):
    adapter = _adapter()
    decoder = _decoder()
    ff = decoder.transformer_blocks[0].ff
    projection = ff.w2
    bias = ff.w1.bias.detach().clone()
    adapter.install_video_vae_w8a8_swiglu(decoder)
    assert isinstance(ff.w1, adapter._W8A8SwiGLU)
    assert ff.w2 is projection
    assert torch.equal(ff.w1.bias, bias)
    assert ff.w1.bias.dtype == torch.float32
    assert ff.w1.weight.dtype == torch.int8
    ff.w1 = nn.Identity()
    x = torch.randn(2, 32)
    assert torch.equal(ff._forward_impl(x), projection(x))


def test_zero_weight_scales_are_finite():
    linear = nn.Linear(32, 64)
    with torch.no_grad():
        linear.weight.zero_()
    adapter = _adapter()._W8A8SwiGLU(linear)
    assert torch.count_nonzero(adapter.weight) == 0
    assert torch.equal(adapter.scale, torch.ones(64))


@pytest.mark.parametrize("kind", ["ungated", "gelu", "no_bias"])
def test_reject_decoder_without_compatible_expansion(native, kind):
    decoder = _decoder()
    ff = decoder.transformer_blocks[0].ff
    if kind == "ungated":
        ff.use_gated = False
    elif kind == "gelu":
        ff.act_fn = nn.GELU()
    else:
        ff.w1 = nn.Linear(32, 64, bias=False)
    with pytest.raises(ValueError, match="gated SiLU"):
        _adapter().install_video_vae_w8a8_swiglu(decoder)


def test_forward_preserves_shape_and_buffer_identity(monkeypatch):
    adapter = _adapter()._W8A8SwiGLU(nn.Linear(32, 64))
    weight = adapter.weight
    casts = []
    state = {"format": 2}
    npu = ModuleType("torch_npu")
    monkeypatch.setattr(npu, "get_npu_format", lambda tensor: state["format"], raising=False)

    def cast(tensor, layout):
        casts.append(layout)
        state["format"] = layout
        return tensor

    monkeypatch.setattr(npu, "npu_format_cast", cast, raising=False)
    monkeypatch.setattr(
        npu, "npu_dynamic_quant", lambda tensor: (tensor.to(torch.int8), torch.ones(tensor.shape[0])), raising=False
    )
    monkeypatch.setitem(sys.modules, "torch_npu", npu)

    def fused(x, weight, scale, offset, bias, token, output_dtype, *, transpose_x2):
        assert x.dtype == torch.int8
        assert bias.dtype == torch.float32
        assert (weight.shape[-2] if transpose_x2 else weight.shape[-1]) == bias.numel()
        return torch.empty((x.shape[0], bias.numel() // 2), dtype=output_dtype)

    monkeypatch.setattr(torch.ops.mindiesd, "eagle_quant_batch_matmul_swiglu_vae", fused, raising=False)
    x = torch.randn(2, 3, 32)
    assert adapter(x).shape == (2, 3, 32)
    assert adapter(x).dtype == torch.float16
    assert adapter.weight is weight
    assert casts == [29]
    state["format"] = 2
    adapter(x)
    assert adapter.weight is weight
    assert casts == [29, 29]


def test_missing_native_operator_has_actionable_error(native, monkeypatch):
    monkeypatch.setattr(torch.ops, "mindiesd", ModuleType("unavailable_mindie_ops"))
    with pytest.raises(RuntimeError, match="MindIE-SD VAE fused operator"):
        _adapter().install_video_vae_w8a8_swiglu(_decoder())


@pytest.mark.parametrize(
    "options",
    [
        {"device": torch.device("cpu")},
        {"encode_only": True},
        {"lightvae_decoder_path": "unused"},
        {"decoder_source": "unused"},
    ],
)
def test_reject_unsupported_vae_before_loading_checkpoint(mocker, options):
    from vllm_omni.diffusion.models.minimax_h3 import vae

    config = mocker.patch.object(vae, "_load_component_config")
    arguments = {"device": mocker.Mock(spec=torch.device, type="npu"), "use_w8a8_swiglu": True}
    arguments.update(options)
    with pytest.raises(ValueError, match="native MiniMax H3 NPU decoder"):
        vae.MiniMaxH3VideoVAE("unused", **arguments)
    config.assert_not_called()


def test_reject_mxfp8_combination_before_loading_checkpoint(mocker):
    from vllm_omni.diffusion.models.minimax_h3 import vae

    mocker.patch.object(vae, "resolve_h3_vae_mxfp8", return_value=object())
    config = mocker.patch.object(vae, "_load_component_config")
    with pytest.raises(ValueError, match="cannot be combined"):
        vae.MiniMaxH3VideoVAE("unused", device=mocker.Mock(spec=torch.device, type="npu"), use_w8a8_swiglu=True)
    config.assert_not_called()


def _append_block(decoder, act_fn=None):
    block = nn.Module()
    block.ff = nn.Module()
    block.ff.use_gated = True
    block.ff.act_fn = act_fn or nn.SiLU()
    block.ff.w1 = nn.Linear(32, 64)
    block.ff.w2 = nn.Linear(32, 32)
    decoder.transformer_blocks.append(block)
    return block


def test_install_is_idempotent(native):
    adapter = _adapter()
    decoder = _decoder()
    adapter.install_video_vae_w8a8_swiglu(decoder)
    projection = decoder.transformer_blocks[0].ff.w1
    weight = projection.weight
    adapter.install_video_vae_w8a8_swiglu(decoder)
    assert decoder.transformer_blocks[0].ff.w1 is projection
    assert decoder.transformer_blocks[0].ff.w1.weight is weight


def test_install_rejects_partial_previous_install(native):
    adapter = _adapter()
    decoder = _decoder()
    adapter.install_video_vae_w8a8_swiglu(decoder)
    _append_block(decoder)
    with pytest.raises(ValueError, match="partially installed"):
        adapter.install_video_vae_w8a8_swiglu(decoder)


def test_install_rejects_mixed_decoder_before_mutation(native):
    adapter = _adapter()
    decoder = _decoder()
    original = decoder.transformer_blocks[0].ff.w1
    _append_block(decoder, act_fn=nn.GELU())
    with pytest.raises(ValueError, match="gated SiLU"):
        adapter.install_video_vae_w8a8_swiglu(decoder)
    assert decoder.transformer_blocks[0].ff.w1 is original


def test_install_rejects_mismatched_expansion_shape(native):
    adapter = _adapter()
    decoder = _decoder()
    decoder.transformer_blocks[0].ff.w2 = nn.Linear(31, 32)
    with pytest.raises(ValueError, match="gated SiLU"):
        adapter.install_video_vae_w8a8_swiglu(decoder)


def test_install_is_atomic_on_construction_failure(native, monkeypatch):
    adapter = _adapter()
    decoder = _decoder()
    _append_block(decoder)
    original = [block.ff.w1 for block in decoder.transformer_blocks]
    real_init = adapter._W8A8SwiGLU.__init__
    calls = {"count": 0}

    def failing_init(self, linear):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("construction failed")
        real_init(self, linear)

    monkeypatch.setattr(adapter._W8A8SwiGLU, "__init__", failing_init)
    with pytest.raises(RuntimeError, match="construction failed"):
        adapter.install_video_vae_w8a8_swiglu(decoder)
    assert [block.ff.w1 for block in decoder.transformer_blocks] == original
