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


def _projection_model(monkeypatch, enabled, device):
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.qkv_proj = torch.nn.Linear(32, 96)
    block.attn.to_out = torch.nn.ModuleList([torch.nn.Linear(32, 32)])
    block.ff = wav.DiTMLP(32)
    token2wav = torch.nn.Module()
    token2wav.code2wav_dit_model = torch.nn.Module()
    token2wav.code2wav_dit_model.transformer_blocks = torch.nn.ModuleList([block])
    token2wav.to(device)
    monkeypatch.setattr(wav, "_vllm_init_vllm_registered_model", lambda **kwargs: token2wav)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=None), additional_config={"qwen25_dit_bf16": enabled}
    )
    model = wav.Qwen2_5OmniToken2WavForConditionalGenerationVLLM(vllm_config=config)
    return model, (block.attn.qkv_proj, block.attn.to_out[0], block.ff.ff[0], block.ff.ff[3])


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("enabled", [False, True])
def test_projection_cache_after_loading(monkeypatch, enabled):
    if not current_platform.is_cuda() or not current_platform.has_device_capability(80):
        pytest.skip("BF16 projections require NVIDIA SM80 or later")
    model, layers = _projection_model(monkeypatch, enabled, "cuda")
    for value in (1.0, 2.0):
        weights = [(name, torch.full_like(p, value)) for name, p in model.named_parameters()]
        model.load_weights_without_buffers(weights)
        for layer in layers:
            cached = getattr(layer, "_dit_bf16_weight", None)
            if enabled:
                torch.testing.assert_close(cached, torch.full_like(layer.weight, value, dtype=torch.bfloat16))
            else:
                assert cached is None
        assert not any("_dit_bf16_weight" in name for name in model.state_dict())


@pytest.fixture
def cached_cpu_projections(monkeypatch):
    model, layers = _projection_model(monkeypatch, True, "cpu")
    model.use_bf16_projections = True
    for layer in layers:
        layer.register_buffer("_dit_bf16_weight", layer.weight.detach().bfloat16(), persistent=False)
    return model, layers


@pytest.mark.cpu
def test_reset_invalidates_nested_projection_cache(cached_cpu_projections):
    from vllm.model_executor.model_loader.weight_checksum import zero_weights

    from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni import Qwen2_5OmniForConditionalGeneration
    from vllm_omni.worker.mixins import OmniWorkerMixin

    stage = Qwen2_5OmniForConditionalGeneration.__new__(Qwen2_5OmniForConditionalGeneration)
    torch.nn.Module.__init__(stage)
    stage.token2wav, layers = cached_cpu_projections

    class WorkerBase:
        def reset_weights(self):
            for layer in layers:
                assert layer._dit_bf16_weight is None
            zero_weights(stage)

    class Worker(OmniWorkerMixin, WorkerBase):
        def __init__(self):
            self.model_runner = SimpleNamespace(get_model=lambda: stage)

    worker = Worker()
    worker.reset_weights()
    assert all(torch.count_nonzero(layer.weight) == 0 for layer in layers)
    worker.reset_weights()
    stage.token2wav = None
    worker.reset_weights()


def _reload_projections(model, value):
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    config = SimpleNamespace(
        model_config=SimpleNamespace(quantization=None), load_config=LoadConfig(), lora_config=None
    )
    weights = ((name, torch.full_like(p, value)) for name, p in model.named_parameters())
    reload_weights(config, model, weights, None, is_checkpoint_format=False)


@pytest.mark.cpu
@torch.inference_mode()
def test_inplace_reload_drops_ineligible_cache(cached_cpu_projections):
    model, layers = cached_cpu_projections
    _reload_projections(model, 2.0)
    for layer in layers:
        assert layer._dit_bf16_weight is None
        torch.testing.assert_close(layer.weight, torch.full_like(layer.weight, 2.0))


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("enabled", [False, True])
@torch.inference_mode()
def test_inplace_projection_reload(monkeypatch, enabled):
    if not current_platform.is_cuda() or not current_platform.has_device_capability(80):
        pytest.skip("BF16 projections require NVIDIA SM80 or later")
    model, layers = _projection_model(monkeypatch, enabled, "cuda")
    model.load_weights_without_buffers((name, torch.ones_like(p)) for name, p in model.named_parameters())
    for value in (2.0, 3.0):
        if value == 3.0:
            model.invalidate_weight_caches()
        _reload_projections(model, value)
        for layer in layers:
            if enabled:
                torch.testing.assert_close(layer._dit_bf16_weight, layer.weight.bfloat16())
            else:
                assert not hasattr(layer, "_dit_bf16_weight")
            x = torch.ones(1, 65, layer.in_features, device="cuda")
            torch.testing.assert_close(wav._project(layer, x), layer(x), rtol=0, atol=0)
        assert not any("_dit_bf16_weight" in name for name in model.state_dict())
