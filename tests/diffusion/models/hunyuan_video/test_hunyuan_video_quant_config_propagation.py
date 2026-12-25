# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Component loading and quantization in both HunyuanVideo 1.5 pipelines."""

from types import SimpleNamespace

import PIL.Image
import pytest
import torch

import vllm_omni.diffusion.models.hunyuan_video.pipeline_hunyuan_video_1_5 as t2v_module
import vllm_omni.diffusion.models.hunyuan_video.pipeline_hunyuan_video_1_5_i2v as i2v_module
from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_i2v_pre_process_uses_single_request_prompt():
    preprocess = i2v_module.get_hunyuan_video_15_i2v_pre_process_func(SimpleNamespace())
    image = PIL.Image.new("RGB", (640, 320))
    request = SimpleNamespace(
        prompt={"prompt": "turn this into a video", "multi_modal_data": {"image": image}},
        sampling_params=SimpleNamespace(height=None, width=None),
    )

    result = preprocess(request)

    assert result is request
    assert request.sampling_params.height == 448
    assert request.sampling_params.width == 896


@pytest.mark.parametrize("pipeline_cls", [t2v_module.HunyuanVideo15Pipeline, i2v_module.HunyuanVideo15I2VPipeline])
def test_pipeline_component_loading(monkeypatch, mocker, pipeline_cls):
    is_i2v = pipeline_cls is i2v_module.HunyuanVideo15I2VPipeline
    prefetch = mocker.MagicMock()
    load = mocker.MagicMock()
    transformer = mocker.MagicMock()
    processor = mocker.MagicMock()
    monkeypatch.setattr(t2v_module, "get_local_device", lambda: "cpu")
    monkeypatch.setattr(t2v_module, "prefetch_subfolders", prefetch)
    monkeypatch.setattr(t2v_module, "from_pretrained_with_prefetch", load)
    monkeypatch.setattr(i2v_module, "from_pretrained_with_prefetch", load)
    for component in (
        "Qwen2Tokenizer",
        "ByT5Tokenizer",
        "AutoConfig",
        "T5EncoderModel",
        "FlowMatchEulerDiscreteScheduler",
    ):
        monkeypatch.setattr(t2v_module, component, mocker.MagicMock())
    monkeypatch.setattr(i2v_module, "SiglipImageProcessor", processor)
    monkeypatch.setattr(t2v_module, "get_transformer_config_kwargs", lambda *_: {})
    monkeypatch.setattr(t2v_module, "HunyuanVideo15Transformer3DModel", transformer)

    config = mocker.MagicMock(
        spec=OmniDiffusionConfig,
        model="fake-model",
        dtype=torch.bfloat16,
        flow_shift=3.0,
        tf_model_config=TransformerConfig(params={"use_meanflow": True}),
        quantization_config=object(),
        enable_diffusion_pipeline_profiler=False,
    )
    pipe = pipeline_cls(od_config=config)

    transformer.assert_called_once_with(od_config=config, quant_config=config.quantization_config)
    assert pipe.scheduler._shift == config.flow_shift
    assert pipe.use_meanflow
    assert pipe.support_image_input is is_i2v
    assert ("image_encoder" in pipe._encoder_modules) is is_i2v
    assert [source.prefix for source in pipe.weights_sources] == ["transformer.", "text_encoder_2."]
    folders = ["tokenizer", "text_encoder", "tokenizer_2", "text_encoder_2"]
    if is_i2v:
        folders += ["image_encoder", "feature_extractor"]
        processor.from_pretrained.assert_called_once_with(
            config.model, subfolder="feature_extractor", local_files_only=False
        )
        assert pipe.image_encoder is not None
    else:
        processor.from_pretrained.assert_not_called()
        assert not hasattr(pipe, "image_encoder")
    folders += ["vae", "scheduler"]
    prefetch.assert_called_once_with(config.model, folders, local_files_only=False)
    assert all(call.kwargs["prefetch_list"] == folders for call in load.call_args_list)
    assert [call.kwargs["subfolder"] for call in load.call_args_list] == (
        ["text_encoder", "image_encoder", "vae"] if is_i2v else ["text_encoder", "vae"]
    )
    assert load.call_args.kwargs["torch_dtype"] == torch.float32
