# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A Qwen-Image denoise loop must give a request the same bits alone and in a batch."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
from vllm.config import set_current_vllm_config

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.batch_invariance import init_batch_invariance
from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.models.qwen_image.qwen_image_transformer import QwenImageTransformer2DModel
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

PROMPT_LENGTHS = (9, 4, 13, 6)


class _Pipeline(QwenImagePipeline):
    def __init__(self, transformer):
        torch.nn.Module.__init__(self)
        self.transformer = transformer
        self._interrupt = False
        self.od_config = SimpleNamespace(enable_cfg_batching=False, cache_backend="none")
        self.scheduler = SimpleNamespace(set_begin_index=lambda _index: None)

    def progress_bar(self, total):
        return nullcontext(SimpleNamespace(update=lambda: None))

    def scheduler_step_maybe_with_cfg(self, noise, _t, latents, _do_cfg):
        return latents - 0.3 * noise


def _denoise(pipeline, prompts, latents, rows):
    lengths = [PROMPT_LENGTHS[row] for row in rows]
    mask = torch.arange(max(lengths), device="cuda") < torch.tensor(lengths, device="cuda")[:, None]
    embeds = prompts[rows, : max(lengths)].masked_fill(~mask[..., None], 0)
    return pipeline.diffuse(
        prompt_embeds=embeds,
        prompt_embeds_mask=mask.long(),
        negative_prompt_embeds=prompts[rows, -3:],
        negative_prompt_embeds_mask=torch.ones(len(rows), 3, dtype=torch.long, device="cuda"),
        latents=latents[rows],
        img_shapes=[[(1, 16, 16)]] * len(rows),
        txt_seq_lens=lengths,
        negative_txt_seq_lens=[3] * len(rows),
        timesteps=torch.tensor([900.0, 500.0, 100.0], device="cuda"),
        do_true_cfg=True,
        guidance=None,
        true_cfg_scale=4.0,
    )


def _worker(_rank, path, eager):
    current_omni_platform.set_device(torch.device("cuda", 0))
    od_config = OmniDiffusionConfig.from_kwargs(
        model_class_name="QwenImagePipeline",
        num_gpus=1,
        dtype=torch.bfloat16,
        diffusion_attention_config={"default": "TORCH_SDPA"},
        linear_backend="TORCH",
        enforce_eager=eager,
    )
    init_batch_invariance(od_config)
    vllm_config = create_diffusion_vllm_config(torch.device("cuda"), od_config)
    init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method=f"file://{path}")
    initialize_model_parallel()
    generator = torch.Generator(device="cuda").manual_seed(0)
    with set_current_vllm_config(vllm_config), set_current_diffusion_config(od_config):
        model = QwenImageTransformer2DModel(od_config, num_layers=2).to("cuda", torch.bfloat16).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(mean=0.0, std=0.02, generator=generator)
        prompts = torch.randn(4, 16, 3584, generator=generator, device="cuda").bfloat16()
        latents = torch.randn(4, 256, 64, generator=generator, device="cuda").bfloat16()
        if not eager:
            model = regionally_compile(model, dynamic=True, options=model.inductor_compile_options)
        pipeline = _Pipeline(model)
        with torch.inference_mode(), set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config):
            batch = _denoise(pipeline, prompts, latents, [0, 1, 2, 3])
            assert torch.isfinite(batch).all()
            for pipeline.od_config.enable_cfg_batching in (False, True):
                alone = torch.cat([_denoise(pipeline, prompts, latents, [row]) for row in range(4)])
                assert torch.equal(alone, batch)
                assert torch.equal(_denoise(pipeline, prompts, latents, [3, 0]), batch[[3, 0]])


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("eager", [False, True], ids=["compiled", "eager"])
def test_request_is_bit_identical_alone_and_in_a_batch(tmp_path, monkeypatch, eager):
    """A new process, because vLLM's batch-invariant operators replace PyTorch's for good."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    mp.start_processes(_worker, args=(str(tmp_path / "distributed"), eager), nprocs=1, start_method="spawn")
