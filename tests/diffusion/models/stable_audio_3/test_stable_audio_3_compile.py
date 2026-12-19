# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.stable_audio_3.pipeline_stable_audio_3 import StableAudio3Pipeline
from vllm_omni.diffusion.models.stable_audio_3.stable_audio_3_transformer import DiffusionTransformer, RMSNorm
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_stable_audio_3_runner_compiles_the_denoising_blocks(monkeypatch):
    dit = DiffusionTransformer(embed_dim=128, depth=2, num_heads=2)
    pipeline = object.__new__(StableAudio3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.diffusion_model = SimpleNamespace(model=dit)
    pipeline.transformer = pipeline.diffusion_model.model
    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = pipeline
    runner.od_config = SimpleNamespace(
        diffusion_compile_granularity="regional", diffusion_compile_dynamic=True, diffusion_use_graph=False
    )
    compile_block = Mock(side_effect=lambda fn, **kwargs: fn)
    monkeypatch.setattr(torch, "compile", compile_block)

    runner._compile_pipeline_transformers()

    assert pipeline.transformer is pipeline.diffusion_model.model
    assert [c.args[0] for c in compile_block.call_args_list] == [layer.forward for layer in dit.transformer.layers]
    for call in compile_block.call_args_list:
        assert call.kwargs["options"]["emulate_precision_casts"] is True


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("force_fp32", [False, True])
def test_compiled_stable_audio_3_rms_norm_matches_eager(force_fp32):
    norm = RMSNorm(64, force_fp32=force_fp32).to(device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(norm, dynamic=True, fullgraph=True, options=DiffusionTransformer.inductor_compile_options)
    with torch.inference_mode():
        for length in (17, 130):
            x = torch.randn(2, length, 8, 64, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
            torch.testing.assert_close(compiled(x), norm(x), rtol=0, atol=0)
