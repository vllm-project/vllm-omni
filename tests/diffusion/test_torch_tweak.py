# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import inspect

import pytest
import torch
import torch.nn as nn

import vllm_omni.diffusion.torch_tweak as torch_tweak_module
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.torch_tweak import tune_with_torch_tweak

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Vae(nn.Linear):
    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * self(x)


class _Pipeline(nn.Module):
    _dit_modules = ("transformer",)

    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Linear(2, 1)
        self.text_encoder = nn.Linear(2, 1)
        self.vae = _Vae(2, 1)


@pytest.fixture
def on_xpu(monkeypatch):
    monkeypatch.setattr(torch_tweak_module.current_omni_platform, "is_xpu", lambda: True)


@pytest.fixture
def eager_torch_tweak(monkeypatch, tmp_path):
    online_tuned_module = pytest.importorskip("torch_tweak.torch.module.online_tuned_module")
    import torch_tweak.torch as tt
    from torch_tweak.torch.backend import TorchEagerBackend

    monkeypatch.setenv("TORCH_TWEAK_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        online_tuned_module,
        "borrowed_module_strategy",
        lambda device, **kwargs: tt.OneBackendStrategy(TorchEagerBackend()),
    )
    return tmp_path


def _tune(pipeline: nn.Module, **torch_tweak) -> None:
    od_config = OmniDiffusionConfig(model="org/model", additional_config={"torch_tweak": torch_tweak})
    tune_with_torch_tweak(pipeline, od_config, torch.device("cpu"))


def test_stage_without_torch_tweak_is_not_tuned():
    tuned = tune_with_torch_tweak(_Pipeline(), OmniDiffusionConfig(model="org/model"), torch.device("cpu"))

    assert tuned is False


def test_torch_tweak_outside_xpu_is_rejected(monkeypatch):
    monkeypatch.setattr(torch_tweak_module.current_omni_platform, "is_xpu", lambda: False)

    with pytest.raises(ValueError, match="requires an Intel XPU"):
        _tune(_Pipeline())


@pytest.mark.parametrize(
    ("od_config_kwargs", "message"),
    [
        ({"parallel_config": DiffusionParallelConfig(tensor_parallel_size=2)}, "single-GPU"),
        ({"enable_cpu_offload": True}, "CPU offloading"),
        ({"cache_backend": "cache_dit"}, "cache_backend='none'"),
        ({"diffusion_use_graph": True}, "diffusion_use_graph=False"),
    ],
)
def test_conflicting_stage_features_are_rejected(on_xpu, od_config_kwargs, message):
    od_config = OmniDiffusionConfig(model="org/model", additional_config={"torch_tweak": {}}, **od_config_kwargs)

    with pytest.raises(ValueError, match=message):
        tune_with_torch_tweak(_Pipeline(), od_config, torch.device("cpu"))


def test_dit_modules_are_tuned_by_default(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    _tune(pipeline)

    pipeline.transformer(torch.ones(1, 2))
    pipeline.text_encoder(torch.ones(1, 2))

    assert sorted(path.name for path in eager_torch_tweak.iterdir()) == ["transformer"]


def test_modules_setting_tunes_a_method(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    x = torch.ones(1, 2)
    expected = pipeline.vae.decode(x)
    _tune(pipeline, modules=["vae.decode"])

    outputs = [pipeline.vae.decode(x) for _ in range(2)]
    pipeline.transformer(x)

    assert [path.name for path in eager_torch_tweak.iterdir()] == ["vae.decode"]
    torch.testing.assert_close(outputs, [expected, expected])


def test_tuned_forward_keeps_the_signature(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    expected = inspect.signature(pipeline.transformer.forward)
    _tune(pipeline)

    assert inspect.signature(pipeline.transformer.forward) == expected


def test_tuned_forward_keeps_the_module_hooks(on_xpu, eager_torch_tweak):
    pipeline = _Pipeline()
    calls = []
    pipeline.transformer.register_forward_hook(lambda module, args, output: calls.append(output))
    _tune(pipeline)

    outputs = [pipeline.transformer(torch.ones(1, 2)) for _ in range(2)]

    torch.testing.assert_close(calls, outputs)
