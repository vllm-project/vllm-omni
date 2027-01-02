# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext

import pytest
import torch
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLVisionConfig

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import StructureFacts, _postcheck
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.mark.parametrize(
    "backend,construction_device,reference_device",
    [
        (WeightBackend.LEGACY, "cpu", "cpu"),
        (WeightBackend.LEGACY, "cuda", "cuda"),
        (WeightBackend.UNIFIED, "cpu", "cpu"),
        (WeightBackend.UNIFIED, "cuda", "cpu"),
    ],
    ids=["legacy-cpu", "legacy-cuda", "unified-cpu", "unified-cuda"],
)
def test_native_encoder_preserves_vision_rotary_state(
    backend, construction_device, reference_device, monkeypatch, tmp_path
):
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
    with torch.device(reference_device):
        reference = encoder_module.MiniMaxH3Qwen3VLVisionRotaryEmbedding(36)
    owner = object()
    set_process_weight_backend(backend, owner=owner)
    try:
        unified = backend is WeightBackend.UNIFIED
        with (
            torch.device(construction_device),
            StructureContext() if unified else nullcontext() as context,
        ):
            encoder = encoder_module.MiniMaxH3Qwen3VLEncoder(
                str(tmp_path), device=torch.device("cuda"), load_model=True
            )
            rotary = encoder.vision.rotary_pos_emb
            assert rotary._inv_freq.device.type == reference_device
            assert rotary._inv_freq.dtype == torch.float32
            assert torch.equal(rotary._inv_freq, reference._inv_freq)
            assert all(
                parameter.is_meta if unified else parameter.device.type == construction_device
                for parameter in encoder.parameters()
            )
            assert torch.equal(rotary(64), reference(64))
            if unified:
                _postcheck(dict(encoder.named_modules()), frozenset(), StructureFacts())
                context.check_violations()
            encoder.to(dtype=torch.float16)
            assert rotary._inv_freq.dtype == torch.float32
            assert torch.equal(rotary(64), reference(64))
    finally:
        clear_process_weight_backend(owner=owner)


@pytest.mark.parametrize(
    "quant,offload,reference_device", [(None, "module", "cpu"), ("fp8", "module", "cuda"), (None, None, "cuda")]
)
def test_deferred_native_vision_arithmetic_matches_pipeline_load_policy(
    quant, offload, reference_device, monkeypatch, tmp_path
):
    """Metadata-only native encoder defers exact arithmetic without retaining CUDA state."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3.unified_build import vision_rotary_device

    config = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=72,
        intermediate_size=64,
        num_heads=1,
        num_position_embeddings=16,
        out_hidden_size=72,
        patch_size=2,
        deepstack_visual_indexes=[0],
    )
    Qwen3VLConfig(vision_config=config.to_dict()).save_pretrained(tmp_path)
    policy = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        weight_backend="unified",
        diffusion_offload=offload,
        quantization_config=quant,
    )
    monkeypatch.setattr(encoder_module, "MiniMaxH3Qwen3VLTextModel", lambda *args, **kwargs: nn.Identity())
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        with StructureContext() as context:
            encoder = encoder_module.MiniMaxH3Qwen3VLEncoder(
                str(tmp_path),
                device=torch.device("cuda"),
                load_model=True,
                vision_rotary_device=vision_rotary_device(policy, torch.device("cuda")),
            )
            assert all(parameter.is_meta for parameter in encoder.parameters())
            assert encoder.vision.rotary_pos_emb._inv_freq.device.type == "cpu"
            context.check_violations()
        with torch.device(reference_device):
            reference = encoder_module.MiniMaxH3Qwen3VLVisionRotaryEmbedding(36)
        rotary = encoder.vision.rotary_pos_emb
        grid = torch.tensor([[1, 8, 8]], device="cuda")
        with torch.device("meta"):
            reference_model = encoder_module.MiniMaxH3Qwen3VLVisionModel(
                config, rotary_device=torch.device(reference_device)
            )
        expected = reference_model.rot_pos_emb(grid)
        reference_model.to_empty(device="cuda")
        with torch.no_grad():
            for parameter in reference_model.parameters():
                parameter.normal_(std=0.02)
        encoder.vision.to_empty(device="cuda")
        pixels = torch.randn(64, 3 * config.temporal_patch_size * config.patch_size**2, device="cuda")
        for dtype in (torch.bfloat16, torch.float16):
            encoder.to(dtype=dtype)
            reference_model.to(dtype=dtype)
            encoder.vision.load_state_dict(reference_model.state_dict())
            torch.testing.assert_close(rotary(64), reference(64), rtol=0, atol=0)
            torch.testing.assert_close(encoder.vision.rot_pos_emb(grid), expected, rtol=0, atol=0)
            with torch.no_grad():
                actual_hidden, actual_deepstack = encoder.vision(pixels.to(dtype), grid)
                expected_hidden, expected_deepstack = reference_model(pixels.to(dtype), grid)
            torch.testing.assert_close(actual_hidden, expected_hidden, rtol=0, atol=0)
            assert len(actual_deepstack) == len(expected_deepstack) == 1
            torch.testing.assert_close(actual_deepstack[0], expected_deepstack[0], rtol=0, atol=0)
            assert rotary._inv_freq.device.type == "cpu"
            assert not any(
                isinstance(value, torch.Tensor) and value.device.type == "cuda" for value in vars(rotary).values()
            )
    finally:
        clear_process_weight_backend(owner=owner)
