# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VLLM_BATCH_INVARIANT=1 must only change the workers it can make batch-invariant."""

import pytest
import torch
from vllm.platforms.interface import DeviceCapability

from vllm_omni.diffusion import batch_invariance
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

CONFIG = {
    "model_class_name": "QwenImagePipeline",
    "dtype": "bf16",
    "num_gpus": 1,
    "diffusion_attention_config": {"default": "TORCH_SDPA"},
}
CUSTOM_PIPELINE = {"pipeline_class": "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image.QwenImagePipeline"}


@pytest.fixture
def init(monkeypatch, mocker):
    """Run ``init_batch_invariance`` on a mocked A100 and return the installer and the warning."""
    platform = type(current_omni_platform)
    mocker.patch.object(platform, "is_cuda", return_value=True)
    mocker.patch.object(platform, "get_device_capability", return_value=DeviceCapability(8, 0))
    monkeypatch.setitem(vars(batch_invariance.envs), "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(batch_invariance, "_enabled", False)
    install = mocker.patch.object(batch_invariance.batch_invariant, "init_batch_invariance")
    warning = mocker.patch.object(batch_invariance.logger, "warning")

    def run(**changes):
        batch_invariance.init_batch_invariance(OmniDiffusionConfig.from_kwargs(**(CONFIG | changes)))
        return install, warning

    return run


@pytest.mark.parametrize(
    "changes",
    [{}, {"enforce_eager": True}, {"model_class_name": None, "custom_pipeline_args": CUSTOM_PIPELINE}],
    ids=["compiled", "eager", "custom_pipeline"],
)
def test_operators_are_installed_for_a_supported_worker(init, changes):
    install, warning = init(**changes)
    install.assert_called_once_with()
    warning.assert_not_called()
    assert batch_invariance.is_batch_invariant()


@pytest.mark.parametrize(
    "changes",
    [
        {"model_class_name": "WanPipeline"},
        {"model_class_name": "Magi2VideoPipeline"},
        {"model_class_name": "QwenImageEditPipeline"},
        {"model_class_name": "QwenImageDMD2Pipeline"},
        {"dtype": "fp16"},
        {"quantization_config": {"method": "fp8"}},
        {"num_gpus": 2},
        {"diffusion_attention_config": None},
        {"diffusion_attention_config": {"default": "FLASH_ATTN"}},
        {"step_execution": True},
        {"cache_backend": "cache_dit"},
        {"diffusion_compile_granularity": "full"},
        {"diffusion_compile_dynamic": False},
        {"diffusion_attention_schedule": {"profiles": {"flash": {"default": "FLASH_ATTN"}}}},
    ],
    ids=str,
)
def test_unsupported_worker_warns_and_keeps_its_operators(init, changes):
    install, warning = init(**changes)
    install.assert_not_called()
    warning.assert_called_once()
    assert not batch_invariance.is_batch_invariant()


@pytest.mark.parametrize("changes", [{"is_cuda": False}, {"get_device_capability": DeviceCapability(7, 5)}], ids=str)
def test_unsupported_device_keeps_its_operators(init, mocker, changes):
    mocker.patch.multiple(type(current_omni_platform), **{k: mocker.Mock(return_value=v) for k, v in changes.items()})
    install, warning = init()
    install.assert_not_called()
    warning.assert_called_once()


def test_the_vae_can_still_read_the_tf32_flag(init, monkeypatch):
    """vLLM only sets the flags of single operators, after which PyTorch refuses to read the shared one."""
    cudnn = torch.backends.cudnn
    monkeypatch.setattr(cudnn, "allow_tf32", cudnn.allow_tf32)
    install, _warning = init(num_gpus=2)

    def set_operator_flags():
        cudnn.conv.fp32_precision = cudnn.rnn.fp32_precision = "ieee"

    install.side_effect = set_operator_flags
    init()
    assert cudnn.allow_tf32 is False


def test_nothing_happens_without_the_switch(init, monkeypatch):
    monkeypatch.setitem(vars(batch_invariance.envs), "VLLM_BATCH_INVARIANT", False)
    install, warning = init()
    install.assert_not_called()
    warning.assert_not_called()


def test_only_a_supported_model_can_share_the_process(init):
    init()
    install, _warning = init(enforce_eager=True)
    install.assert_called_once_with()
    with pytest.raises(RuntimeError, match="no cache_backend"):
        init(cache_backend="cache_dit")
