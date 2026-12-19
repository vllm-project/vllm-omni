# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from vllm.platforms import current_platform

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.qwen2_5_omni import qwen2_5_omni_token2wav as wav

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
@pytest.mark.parametrize("options", [{}, {"qwen25_dit_bf16": False}, {"qwen25_dit_bf16": True}])
def test_config_cpu_fallback(monkeypatch, options):
    monkeypatch.setattr(wav, "_vllm_init_vllm_registered_model", lambda **kwargs: torch.nn.Identity())
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=None), additional_config=options)
    model = wav.Qwen2_5OmniToken2WavForConditionalGenerationVLLM(vllm_config=config)
    assert not model.use_bf16_projections
    options["qwen25_dit_bf16"] = "false"
    with pytest.raises(ValueError, match="must be a boolean"):
        wav.Qwen2_5OmniToken2WavForConditionalGenerationVLLM(vllm_config=config)


@pytest.mark.cpu
def test_mlp_preserves_default_and_gradients():
    mlp = wav.DiTMLP(32)
    x = torch.randn(2, 65, 32, requires_grad=True)
    expected = torch.nn.Sequential(*mlp.ff)(x)
    for layer in (mlp.ff[0], mlp.ff[3]):
        wav._cache_bf16_weight(layer)
        assert layer._dit_bf16_weight is None
    actual = mlp(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    assert x.grad is not None


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("bias", [False, True])
def test_bf16_projection_and_reload(bias):
    if not current_platform.is_cuda() or not current_platform.has_device_capability(80):
        pytest.skip("BF16 projections require NVIDIA SM80 or later")
    layer = torch.nn.Linear(128, 384, bias=bias, device="cuda")
    x = torch.randn(1, 65, 128, device="cuda")
    with torch.inference_mode():
        torch.testing.assert_close(wav._project(layer, x), layer(x), rtol=0, atol=0)
        for _ in range(2):
            layer.weight.normal_()
            wav._cache_bf16_weight(layer)
            assert "_dit_bf16_weight" not in layer.state_dict()
            expected = torch.mm(x[0].bfloat16(), layer.weight.bfloat16().T, out_dtype=torch.float32)
            if bias:
                expected += layer.bias
            actual = wav._project(layer, x)
            torch.testing.assert_close(actual, expected.unsqueeze(0), rtol=0, atol=0)
        for other in (x[:, :63], x.expand(2, -1, -1)):
            torch.testing.assert_close(wav._project(layer, other), layer(other), rtol=0, atol=0)
    wav._project(layer, x).sum().backward()
    assert layer.weight.grad is not None


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("enabled", [False, True])
def test_projection_cache_after_loading(monkeypatch, enabled):
    if not current_platform.is_cuda() or not current_platform.has_device_capability(80):
        pytest.skip("BF16 projections require NVIDIA SM80 or later")
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.qkv_proj = torch.nn.Linear(32, 96)
    block.attn.to_out = torch.nn.ModuleList([torch.nn.Linear(32, 32)])
    block.ff = wav.DiTMLP(32)
    token2wav = torch.nn.Module()
    token2wav.code2wav_dit_model = torch.nn.Module()
    token2wav.code2wav_dit_model.transformer_blocks = torch.nn.ModuleList([block])
    token2wav.to("cuda")
    monkeypatch.setattr(wav, "_vllm_init_vllm_registered_model", lambda **kwargs: token2wav)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=None), additional_config={"qwen25_dit_bf16": enabled}
    )
    model = wav.Qwen2_5OmniToken2WavForConditionalGenerationVLLM(vllm_config=config)
    for value in (1.0, 2.0):
        weights = [(name, torch.full_like(p, value)) for name, p in model.named_parameters()]
        model.load_weights_without_buffers(weights)
        for layer in (block.attn.qkv_proj, block.attn.to_out[0], block.ff.ff[0], block.ff.ff[3]):
            cached = getattr(layer, "_dit_bf16_weight", None)
            if enabled:
                torch.testing.assert_close(cached, torch.full_like(layer.weight, value, dtype=torch.bfloat16))
            else:
                assert cached is None
        assert not any("_dit_bf16_weight" in name for name in model.state_dict())
