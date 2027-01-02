# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host plans preserve the checkpoint bindings selected for this worker."""

import os

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.model_loader.host_weight_plan import build_checkpoint_binding_plan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("with_encoder", [False, True])
@pytest.mark.parametrize("checkpoint_read_backend", ["mmap", "direct_io"])
def test_selected_checkpoint_bindings_survive_encoder_fallback(tmp_path, with_encoder, checkpoint_read_backend):
    pipeline = nn.Module()
    pipeline.transformer = nn.Linear(2, 2, bias=False)
    pipeline.transformer.register_buffer("scale", torch.ones(1), persistent=False)
    pipeline.transformer.register_buffer("initialized", torch.ones(1))
    pipeline.encoder = nn.Linear(2, 2, bias=False)
    path = str(tmp_path / "selected.safetensors")
    save_file({"raw": torch.ones(2, 2), "factor": torch.ones(1)}, path)
    if checkpoint_read_backend == "direct_io":
        if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
            pytest.skip("O_DIRECT checkpoint loading is Linux-only")
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except OSError as exc:
            pytest.skip(f"test filesystem does not support O_DIRECT: {exc}")
        os.close(fd)

    result = build_checkpoint_binding_plan(
        pipeline,
        dit_modules=(("transformer", pipeline.transformer),),
        encoder_modules=(("encoder", pipeline.encoder),) if with_encoder else (),
        sources=(),
        selected_sources={"transformer.weight": ("raw", path), "transformer.scale": ("factor", path)},
        model_path=None,
        tensor_parallel_size=1,
        online_quantization=False,
        checkpoint_read_backend=checkpoint_read_backend,
    )

    assert result.plan is not None, result.fallback_reason
    assert result.plan.checkpoint_read_backend == checkpoint_read_backend
    assert result.plan.planned_source_prefixes == {"transformer."}
    assert {key: (binding.checkpoint_key, binding.file_path) for key, binding in result.plan.bindings.items()} == {
        "transformer.weight": ("raw", path),
        "transformer.scale": ("factor", path),
    }
    if with_encoder:
        assert "encoder.weight" in result.fallback_reason
