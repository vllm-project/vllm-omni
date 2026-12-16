# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pipeline initialization preserves checkpoint revision and CUDA VAE policy."""

import pytest
import torch
from transformers import PretrainedConfig

from vllm_omni.diffusion.data import DiffusionKVCacheMode, OmniDiffusionConfig
from vllm_omni.diffusion.models.hunyuan_image3 import pipeline_hunyuan_image3 as pipeline
from vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_tokenizer import TokenizerWrapper

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(params=[("org/model", "commit-a"), ("org/model", None), ("/local/checkpoint", None)])
def checkpoint(request, mocker):
    model, revision = request.param
    config = mocker.Mock(spec=OmniDiffusionConfig)
    config.model = model
    config.revision = revision
    config.weight_sharing = None
    config.diffusion_kv_mode = DiffusionKVCacheMode.PAGED_SCHEDULER
    # Pipeline startup resolves the default attention schedule (subscripts its
    # entries); an unset optional config must be None, not an auto-created Mock.
    config.diffusion_attention_schedule = None
    config.additional_config = {}
    hf_config = PretrainedConfig(vae_downsample_factor=[8, 8], patch_size=2, vae={})
    get_config = mocker.patch.object(pipeline, "get_config", return_value=hf_config)
    generation = mocker.patch.object(pipeline.GenerationConfig, "from_pretrained")
    tokenizer = mocker.patch(
        "vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_tokenizer.AutoTokenizer.from_pretrained"
    )
    return config, get_config, generation, tokenizer


def assert_checkpoint_reads(config, get_config, generation, tokenizer):
    get_config.assert_called_once_with(config.model, trust_remote_code=True, revision=config.revision)
    generation.assert_called_once_with(config.model, revision=config.revision)
    tokenizer.assert_called_once_with(config.model, revision=config.revision)


def test_preprocessor_uses_checkpoint_revision(checkpoint, mocker):
    config, get_config, generation, tokenizer = checkpoint
    mocker.patch.object(pipeline, "HunyuanImage3ImageProcessor")
    assert callable(pipeline.get_hunyuan_image_3_pre_process_func(config))
    assert_checkpoint_reads(config, get_config, generation, tokenizer)


@pytest.mark.parametrize("additional_config", [{}, {"vae_cudnn_benchmark": False}, {"vae_cudnn_benchmark": True}])
@pytest.mark.parametrize("is_cuda", [False, True])
def test_pipeline_uses_checkpoint_revision(checkpoint, mocker, additional_config, is_cuda):
    from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia.autoencoder_blocks import ResnetBlock

    config, get_config, generation, tokenizer = checkpoint
    config.additional_config = additional_config
    block = ResnetBlock(32, 32)
    block.cudnn_benchmark = True
    vae = torch.nn.Sequential(block, torch.nn.Identity())
    mocker.patch.object(pipeline.current_omni_platform, "is_cuda", return_value=is_cuda)

    # Stop after all checkpoint reads; no GPU model or VAE is constructed.
    class CheckpointReadsCompleteError(Exception):
        pass

    mocker.patch.object(
        pipeline.HunyuanImage3PreTrainedModel,
        "__init__",
        lambda self, config: torch.nn.Module.__init__(self),
    )
    mocker.patch.object(pipeline, "HunyuanImage3Model", return_value=torch.nn.Identity())
    mocker.patch(
        "vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan."
        "DistributedAutoencoderKLHunyuan.from_config",
        return_value=vae,
    )
    mocker.patch.object(pipeline, "HunyuanImage3ImageProcessor", side_effect=CheckpointReadsCompleteError)
    model = pipeline.HunyuanImage3Pipeline.__new__(pipeline.HunyuanImage3Pipeline)
    with pytest.raises(CheckpointReadsCompleteError):
        model.__init__(config)
    assert model.weights_sources[0].revision == config.revision
    assert block.cudnn_benchmark is (additional_config.get("vae_cudnn_benchmark", False) if is_cuda else True)
    assert_checkpoint_reads(config, get_config, generation, tokenizer)


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true", [], {}])
def test_pipeline_rejects_invalid_vae_benchmark_before_checkpoint_load(checkpoint, value):
    config, get_config, generation, tokenizer = checkpoint
    config.additional_config = {"vae_cudnn_benchmark": value}
    model = pipeline.HunyuanImage3Pipeline.__new__(pipeline.HunyuanImage3Pipeline)
    with pytest.raises(ValueError, match="vae_cudnn_benchmark must be a boolean"):
        model.__init__(config)
    get_config.assert_not_called()
    generation.assert_not_called()
    tokenizer.assert_not_called()


def test_tokenizer_object_does_not_reload(mocker):
    load = mocker.patch(
        "vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_tokenizer.AutoTokenizer.from_pretrained"
    )
    tokenizer = mocker.Mock()
    assert TokenizerWrapper(tokenizer).tokenizer is tokenizer
    load.assert_not_called()
