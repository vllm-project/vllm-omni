# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import resolve_deploy_yaml
from vllm_omni.model_executor.models.lfm3_audio.model import _TIED_DEPTH_HEAD, Lfm3AudioForConditionalGeneration
from vllm_omni.model_executor.models.lfm3_audio.processing import Lfm3AudioProcessingInfo
from vllm_omni.model_executor.models.lfm3_omni import processing
from vllm_omni.model_executor.models.lfm3_omni.processing import Lfm3OmniProcessingInfo

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_training_export_names_map_to_shared_modules():
    exported = {
        "lfm.model.layers.0.conv.in_proj.weight": "model.language_model.layers.0.conv.in_proj.weight",
        "lfm.model.embed_tokens.weight": "model.language_model.embed_tokens.weight",
        "encoder.downsample.conv_in.weight": "model.audio_encoder.downsample.conv_in.weight",
        "encoder.lfm.lfm.layers.16.feed_forward.w1.weight": "model.audio_encoder.lfm.layers.16.feed_forward.w1.weight",
        "mlp.model.0.weight": "model.audio_projector.layer_norm.weight",
        "mlp.model.1.bias": "model.audio_projector.linear_1.bias",
        "mlp.model.3.weight": "model.audio_projector.linear_2.weight",
        "codebook_embedding.weight": "model.codebook_embedding.weight",
        "depth_linear.weight": "model.depth_decoder.depth_linear.weight",
        "mask_embedding": "model.depth_decoder.mask_embedding",
        "depthformer.model.layers.2.self_attn.q_proj.weight": "model.depth_decoder.model.layers.2.self_attn.q_proj.weight",
        "depth_embeddings.11.embedding.weight": "model.depth_decoder.depth_embeddings.11.embedding.weight",
    }
    weights = [(name, torch.empty(0)) for name in exported]
    mapped = [name for name, _ in Lfm3AudioForConditionalGeneration.hf_to_vllm_mapper.apply(weights)]
    assert mapped == list(exported.values())
    assert _TIED_DEPTH_HEAD.search("model.depth_decoder.depth_embeddings.3.to_logits.weight")
    assert not any(_TIED_DEPTH_HEAD.search(name) for name in mapped)


def test_load_weights_maps_exported_names_and_skips_tied_depth_heads(monkeypatch):
    # Skip the reference-module construction; a bare nn.Module still undoes the patch cleanly.
    model = Lfm3AudioForConditionalGeneration.__new__(Lfm3AudioForConditionalGeneration)
    torch.nn.Module.__init__(model)
    params = {
        "model.language_model.embed_tokens.weight": torch.zeros(2),
        "model.depth_decoder.depth_embeddings.0.embedding.weight": torch.zeros(2),
        "model.depth_decoder.mask_embedding": torch.zeros(2),
    }
    monkeypatch.setattr(model, "named_parameters", lambda: iter(params.items()), raising=False)
    weights = [
        ("lfm.model.embed_tokens.weight", torch.full((2,), 1.0)),
        ("depth_embeddings.0.embedding.weight", torch.full((2,), 2.0)),
        # The export's copy of the tied head must be skipped, not rejected.
        ("depth_embeddings.0.to_logits.weight", torch.full((2,), 9.0)),
        ("mask_embedding", torch.full((2,), 3.0)),
    ]
    assert model.load_weights(weights) == set(params)
    assert [float(p[0]) for p in params.values()] == [1.0, 2.0, 3.0]


def test_audio_pipelines_reuse_codec_and_override_speech_sampling():
    speech, text = OMNI_PIPELINES["lfm3_audio"], OMNI_PIPELINES["lfm3_audio_text"]
    assert speech.model_arch == text.model_arch == "Lfm3AudioForConditionalGeneration"
    assert [stage.model_stage for stage in speech.stages] == ["lfm3_temporal", "lfm3_code2wav"]
    assert speech.stages[1].model_arch == "Lfm3OmniCode2Wav"
    assert [stage.model_stage for stage in text.stages] == ["lfm3_temporal"]

    deploy = resolve_deploy_yaml(get_deploy_config_path("lfm3_audio.yaml"))
    sampling = deploy["stages"][0]["default_sampling_params"]
    assert sampling["extra_args"] == {
        "audio_temperature": 1.0,
        "audio_top_k": 128,
        "audio_repetition_penalty": 1.1,
        "audio_repetition_window": 4096,
    }
    # Inherited from the LFM3-Omni profile.
    assert sampling["seed"] == 42 and deploy["stages"][0]["enforce_eager"] is True
    assert resolve_deploy_yaml(get_deploy_config_path("lfm3_audio_text.yaml"))["pipeline"] == "lfm3_audio_text"


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [
        ("lfm3_audio", "Lfm3AudioForConditionalGeneration"),
        ("lfm3_omni", "Lfm3OmniForConditionalGeneration"),
    ],
)
def test_checkpoint_config_wins_over_the_vllm_one(tmp_path, model_type, architecture):
    from vllm.transformers_utils.config import get_config

    import vllm_omni.transformers_utils.configs  # noqa: F401

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": [architecture],
                "auto_map": {"AutoConfig": "configuration_checkpoint.CheckpointConfig"},
            }
        )
    )
    (tmp_path / "configuration_checkpoint.py").write_text(
        "from transformers import PreTrainedConfig\n\n\n"
        "class CheckpointConfig(PreTrainedConfig):\n"
        f'    model_type = "{model_type}"\n'
    )
    assert type(get_config(str(tmp_path), trust_remote_code=True)).__name__ == "CheckpointConfig"


@pytest.mark.parametrize(
    ("info_cls", "module", "name"),
    [
        (Lfm3OmniProcessingInfo, "processing_lfm3_omni", "Lfm3OmniProcessor"),
        (Lfm3AudioProcessingInfo, "processing_lfm3_audio", "Lfm3AudioProcessor"),
    ],
)
def test_processor_comes_from_the_checkpoint(monkeypatch, info_cls, module, name):
    # vLLM registers its own class under the checkpoint's processor name and
    # picks it whenever the caller names no class.
    checkpoint_cls = type(name, (), {})
    loaded = []

    def reference_module(model_config, *reference):
        loaded.append(reference)
        return SimpleNamespace(**{name: checkpoint_cls})

    monkeypatch.setattr(processing, "reference_module", reference_module)
    info = info_cls.__new__(info_cls)
    info.ctx = SimpleNamespace(model_config=None, get_hf_processor=lambda typ, **kwargs: (typ, kwargs))

    assert info.get_hf_processor(num_frames=4) == (checkpoint_cls, {"num_frames": 4})
    assert info.get_hf_processor() == (checkpoint_cls, {})
    assert loaded == [(module, name)]
