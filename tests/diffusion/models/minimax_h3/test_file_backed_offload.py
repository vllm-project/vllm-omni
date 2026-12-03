# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise the ``minimax_h3_file_backed_offload`` switch.

The switch no longer carries its own weight transport: it selects the shared
offload chain, so these tests pin the mutual-exclusion contract, the request
behavior it still owns, and the translation the rest of the stack consumes.
"""

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
def test_minimax_h3_rejects_submodule_offload_with_file_backed_offload(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    config = OmniDiffusionConfig(
        num_gpus=1,
        enforce_eager=True,
        enable_submodule_offload=True,
        additional_config={"minimax_h3_file_backed_offload": True},
    )
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(pipeline_module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))

    with pytest.raises(ValueError, match="file-backed offload cannot be combined with other weight management modes"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


def test_minimax_h3_rejects_cache_dit_with_file_backed_offload():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3.time_request import MINIMAX_H3_SHAPE_PLANNER
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.errors import OmniClientError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.load_text_encoder = False
    pipeline.load_vae_encoder = False
    pipeline.partition = "fl2va"
    pipeline.supported_tasks = frozenset({"t2va"})
    pipeline.default_video_shift = 12.0
    pipeline.default_audio_shift = 3.0
    pipeline.device = torch.device("cpu")
    # The request guard reads the transformer before planning; this double only
    # exercises the file-backed Cache-DiT rejection.
    pipeline.transformer = object()
    pipeline.od_config = SimpleNamespace(step_execution=False, diffusion_attention_schedule=None)
    pipeline._file_backed_offload = True
    pipeline._quality_policy = Mock()
    pipeline._quality_policy.resolve.return_value = SimpleNamespace(cache_dit=object())
    pipeline._cache_dit_runtime = Mock()
    pipeline.diffuse = Mock()
    pipeline.decode = Mock()

    conditioning = MiniMaxH3EncoderConditioning(
        hidden_states=torch.ones(1, 5120, dtype=torch.bfloat16),
        token_tags=torch.ones(1, dtype=torch.int64),
        task="t2va",
        height=768,
        width=1344,
        num_frames=124,
        latent_t=MINIMAX_H3_SHAPE_PLANNER.video_latent_t(124),
        audio_t=MINIMAX_H3_SHAPE_PLANNER.audio_latent_t(124 / 24),
    )
    prompt = {
        "prompt": "file-backed Cache-DiT conflict",
        "additional_information": {"encoder_output": conditioning.to_omni_payload()},
    }
    sampling = OmniDiffusionSamplingParams(
        quality="high",
        width=1344,
        height=768,
        fps=24,
        num_frames=124,
        num_inference_steps=50,
        extra_args={"task": "t2va", "aspect_ratio": "16:9"},
    )
    batch = DiffusionRequestBatch(
        [OmniDiffusionRequest(prompt=prompt, sampling_params=sampling, request_id="file-backed-cache-dit")]
    )

    with pytest.raises(OmniClientError, match="Cache-DiT cannot be combined with file-backed offload"):
        pipeline.forward(batch)

    pipeline._cache_dit_runtime.prepare.assert_not_called()
    pipeline.diffuse.assert_not_called()


def _offload_config(**overrides):
    """The fields ``resolve_offload`` reads, without building a diffusion config."""
    from types import SimpleNamespace

    values = {
        "diffusion_offload_config": None,
        "enable_cpu_offload": False,
        "enable_layerwise_offload": False,
        "enable_distributed_layerwise_offload": False,
        "enable_submodule_offload": False,
        "dlo_resident_layers": 0,
        "dlo_use_allgather": True,
        "pin_cpu_memory": True,
        "host_weight_runtime_mode": "disabled",
        "weight_transfer_config": None,
        "weight_sharing": None,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "cache_backend": None,
        "enable_prompt_embed_cache": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_file_backed_switch_selects_the_shared_offload_chain():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.offloader.config import (
        DIT_COMPONENT,
        TEXT_ENCODER_COMPONENT,
        DLOTransfer,
        OffloadStrategy,
        resolve_offload,
    )

    config = _offload_config()
    resolved = MiniMaxH3Pipeline._adopt_file_backed_offload(config)

    assert resolved is resolve_offload(config)
    assert resolved.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
    assert resolved.components == frozenset({DIT_COMPONENT, TEXT_ENCODER_COMPONENT})
    assert all(resolved.transfers[name] is DLOTransfer.RANK_LOCAL for name in resolved.components)
    assert resolved.resident_layers == 1


def test_adoption_replaces_a_policy_already_resolved_by_the_guard():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload_strategy

    config = _offload_config()
    # The constructor's mutual-exclusion guard resolves first.
    assert resolve_offload_strategy(config) is OffloadStrategy.NONE

    MiniMaxH3Pipeline._adopt_file_backed_offload(config)

    assert resolve_offload_strategy(config) is OffloadStrategy.DISTRIBUTED_LAYER_WISE


def test_adopted_selection_keeps_the_encoder_in_the_checkpoint_mmap_plan():
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.offloader.config import TEXT_ENCODER_COMPONENT
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules
    from vllm_omni.diffusion.offloader.offload_plan import BackingKind

    config = _offload_config()
    resolved = MiniMaxH3Pipeline._adopt_file_backed_offload(config)
    plan = MiniMaxH3Pipeline._offload_plan
    encoder = nn.Identity()
    modules = PipelineModules(
        dits=[],
        dit_names=[],
        encoders=[encoder],
        encoder_names=["text_encoder"],
        vaes=[],
        vae_names=[],
    )

    selected = DiffusersPipelineLoader._mmap_encoder_modules(
        modules,
        plan,
        selected=resolved.offloads(TEXT_ENCODER_COMPONENT),
        use_hsdp=False,
        dp_size=1,
        uses_allgather=resolved.uses_allgather(TEXT_ENCODER_COMPONENT),
    )

    assert selected == (("text_encoder", encoder),)
    assert plan.component_backing[TEXT_ENCODER_COMPONENT] is BackingKind.CHECKPOINT_MMAP
    assert TEXT_ENCODER_COMPONENT in plan.one_shot_component_paths


def test_transformerless_adoption_keeps_the_encoder_streaming():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.offloader.config import TEXT_ENCODER_COMPONENT, OffloadStrategy

    config = _offload_config()
    resolved = MiniMaxH3Pipeline._adopt_file_backed_offload(config, load_transformer=False)

    assert resolved.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
    assert resolved.components == frozenset({TEXT_ENCODER_COMPONENT})
    assert resolved.uses_allgather(TEXT_ENCODER_COMPONENT)


def test_file_backed_cold_start_keeps_the_full_partition(monkeypatch):
    """The file-backed switch mmaps the checkpoint, so it fetches the whole partition.

    Scoping the download to the lifecycle would remove the backing store the
    mmap plan reads even when a component is excluded from loading.
    """
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    calls = []

    def fake_download(**kwargs):
        calls.append(list(kwargs["allow_patterns"]))
        return "/downloaded/root"

    monkeypatch.setattr(pipeline_module, "download_weights_from_hf_specific", fake_download)
    pipeline_module._resolve_minimax_h3_model_root(
        "MiniMaxAI/MiniMax-H3",
        None,
        "fl2va",
        load_text_encoder=False,
        load_transformer=False,
        load_vae=False,
        file_backed=True,
    )
    assert calls == [list(pipeline_module.MINIMAX_H3_TASK_DOWNLOAD_PATTERNS["fl2va"])]


@pytest.mark.cpu
def test_file_backed_decode_stage_builds_decoder_only_vaes():
    """The decode stage must not materialize the unused video encoder."""
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    seen = {}

    def video_factory(**kwargs):
        seen["video"] = kwargs
        return object()

    def audio_factory(**kwargs):
        seen["audio"] = kwargs
        return object()

    pipeline._file_backed_vae_factories = (video_factory, audio_factory)
    pipeline._release_stage_cache = lambda: None
    with pipeline._file_backed_vaes():
        pass
    assert seen["video"]["decode_only"] is True
    assert seen["audio"]["decode_only"] is True
