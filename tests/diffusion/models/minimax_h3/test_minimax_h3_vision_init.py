# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native vision arithmetic follows whole-pipeline legacy load placement."""

import pytest
import torch
from torch import nn
from torch.overrides import _get_current_function_mode_stack
from transformers import Qwen3VLConfig, Qwen3VLVisionConfig
from vllm.config import LoadConfig

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader import diffusers_loader as loader_module
from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module
from vllm_omni.diffusion.models.minimax_h3.unified_build import vision_rotary_device
from vllm_omni.diffusion.offloader.config import offload_enabled
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import StructureFacts, _postcheck
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("target", ["cpu", "cuda"])
@pytest.mark.parametrize("offload,hsdp", [(None, False), ("module", False), ("layer", False), (None, True)])
@pytest.mark.parametrize(
    "quant",
    [
        None,
        "fp8",
        {"transformer": {"method": "fp8"}, "text_encoder": None},
        {"text_encoder": {"method": "fp8"}, "transformer": None},
        {"default": {"method": "fp8"}, "text_encoder": None},
        {"transformer": None, "text_encoder": None},
        {"video_vae": {"method": "mxfp8"}, "text_encoder": None, "transformer": None},
    ],
)
def test_vision_arithmetic_matches_actual_legacy_loader(tmp_path, target, offload, hsdp, quant, monkeypatch):
    """The real public legacy config and loader decide the expected placement."""
    common = dict(
        model=str(tmp_path), model_class_name="MiniMaxH3Pipeline", dtype="bfloat16", quantization_config=quant
    )
    settings = (
        {}
        if offload is None
        else {"diffusion_offload_config": {"mode": offload, "components": ["dit", "text_encoder"]}}
    )
    legacy = OmniDiffusionConfig(**common, **settings)
    unified = OmniDiffusionConfig(**common, **settings, weight_backend="unified")
    legacy.parallel_config.use_hsdp = unified.parallel_config.use_hsdp = hsdp
    loader = loader_module.DiffusersPipelineLoader(LoadConfig(), legacy)
    observed = []

    class InitializationReachedError(Exception):
        pass

    def stop(*args, **kwargs):
        modes = [mode for mode in _get_current_function_mode_stack() if type(mode).__name__ == "DeviceContext"]
        observed.append(modes[-1].device if modes else torch.device("cpu"))
        raise InitializationReachedError

    monkeypatch.setattr(loader_module, "initialize_model", stop)
    with pytest.raises(InitializationReachedError):
        loader.load_model("cpu" if offload_enabled(legacy) else target, device=torch.device(target))
    assert observed == [vision_rotary_device(unified, torch.device(target))]
    if isinstance(quant, dict) and quant.get("text_encoder", "default") is None:
        assert unified.quantization_config.resolve("text_encoder") is None
        assert observed == [torch.device(target)]


def test_resident_hsdp_without_quantization_preserves_cpu_derived_arithmetic(tmp_path, monkeypatch):
    """The actual HSDP initializer defers no-quant construction to ambient CPU."""
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="MiniMaxH3Pipeline", dtype="bfloat16")
    config.parallel_config.use_hsdp = True
    loader = loader_module.DiffusersPipelineLoader(LoadConfig(), config)
    observed = []

    class InitializationReachedError(Exception):
        pass

    def stop(*args, **kwargs):
        observed.append(torch.empty(0).device)
        raise InitializationReachedError

    monkeypatch.setattr(loader_module, "initialize_model", stop)
    with pytest.raises(InitializationReachedError):
        loader._init_from_load_format("default", torch.device("cuda"), is_hsdp=True)
    assert observed == [torch.device("cpu")]
    assert vision_rotary_device(config, torch.device("cuda")) == observed[0]


@pytest.mark.parametrize("compute_device", ["cpu", "cuda"])
def test_deferred_vision_constructor_has_only_meta_parameters_and_cpu_state(tmp_path, monkeypatch, compute_device):
    """Selecting CUDA arithmetic must not access CUDA during structure construction."""
    config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=72,
        intermediate_size=64,
        num_heads=1,
        num_position_embeddings=16,
        out_hidden_size=72,
        patch_size=2,
    )
    Qwen3VLConfig(vision_config=config.to_dict()).save_pretrained(tmp_path)
    monkeypatch.setattr(encoder_module, "MiniMaxH3Qwen3VLTextModel", lambda *args, **kwargs: nn.Identity())

    def forbidden(*args, **kwargs):
        pytest.fail("structure-only vision construction accessed CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        with StructureContext() as context:
            encoder = encoder_module.MiniMaxH3Qwen3VLEncoder(
                str(tmp_path),
                device=torch.device("cuda"),
                load_model=True,
                vision_rotary_device=torch.device(compute_device),
            )
            rotary = encoder.vision.rotary_pos_emb
            assert all(parameter.is_meta for parameter in encoder.parameters())
            assert all(buffer.device.type == "cpu" for buffer in encoder.buffers())
            assert rotary._inv_freq.device.type == "cpu"
            assert rotary.compute_device == torch.device(compute_device)
            _postcheck(dict(encoder.named_modules()), frozenset(), StructureFacts())
            context.check_violations()
    finally:
        clear_process_weight_backend(owner=owner)
