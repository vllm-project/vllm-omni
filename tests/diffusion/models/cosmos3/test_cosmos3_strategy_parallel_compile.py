# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cosmos3 recipe parity under tensor, Ring, and classifier-free guidance parallelism."""

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.core_model]


def _worker(rank, mode, granularity, init_method):
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from tests.diffusion.models.cosmos3.test_cosmos3_transformer import _tiny_cosmos3_config
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context
    from vllm_omni.diffusion.hooks import apply_sequence_parallel
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer
    from vllm_omni.platforms import current_omni_platform

    device = current_omni_platform.get_torch_device(rank)
    current_omni_platform.set_device(device)
    tp, ring = (2, 1) if mode == "tp" else (1, 2)
    cfg = 2 if mode == "cfg_ring" else 1
    world = tp * ring * cfg
    parallel_state.init_distributed_environment(
        world_size=world, rank=rank, local_rank=rank, distributed_init_method=init_method, backend="nccl"
    )
    try:
        parallel_state.initialize_model_parallel(
            data_parallel_size=1,
            tensor_parallel_size=tp,
            sequence_parallel_size=ring,
            ring_degree=ring,
            cfg_parallel_size=cfg,
        )
        config = OmniDiffusionConfig(
            diffusion_attention_config=AttentionConfig(
                presets={"sdpa": "TORCH_SDPA", "flash": "FLASH_ATTN"},
                layouts={
                    "sdpa": {"default": "sdpa"},
                    "mixed": {"default": "sdpa", "overrides": [{"attention_role": "cosmos3.gen", "use": "flash"}]},
                },
                schedule={
                    "coordinate": "step_index",
                    "phases": [
                        {"until": 1, "layout": "mixed"},
                        {"until": 2, "layout": "sdpa"},
                        {"until": None, "layout": "mixed"},
                    ],
                },
            ),
            parallel_config=DiffusionParallelConfig(
                tensor_parallel_size=tp, sequence_parallel_size=ring, ring_degree=ring, cfg_parallel_size=cfg
            ),
            num_gpus=world,
            enforce_eager=granularity == "eager",
            diffusion_compile_granularity="regional" if granularity == "eager" else granularity,
        )
        config.tf_model_config = _tiny_cosmos3_config(
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_size=512,
            head_dim=128,
            intermediate_size=512,
            rope_scaling={"mrope_section": [24, 20, 20]},
        )

        def context(step):
            return override_forward_context(
                ForwardContext(
                    omni_diffusion_config=config,
                    denoise_step_idx=step,
                    total_denoise_steps=3,
                    sp_plan_hooks_applied=ring > 1,
                )
            )

        with (
            torch.inference_mode(),
            set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cuda"))),
            set_current_diffusion_config(config),
            context(0),
        ):
            model = Cosmos3VFMTransformer(config).to(device=device, dtype=torch.bfloat16).eval()
            torch.manual_seed(71)
            for parameter in model.parameters():
                if parameter.ndim == 1:
                    parameter.fill_(1)
                else:
                    parameter.normal_(std=0.02)
            model.post_load_weights()
            if ring > 1:
                apply_sequence_parallel(model, SequenceParallelConfig(ring_degree=ring), model._sp_plan)
            values = dict(
                hidden_states=torch.randn(1, 2, 1, 8, 12, device=device, dtype=torch.bfloat16),
                timestep=torch.ones(1, device=device, dtype=torch.bfloat16),
                text_ids=torch.zeros(1, 17, device=device, dtype=torch.long),
                text_mask=torch.ones(1, 17, device=device, dtype=torch.long),
                video_shape=(1, 8, 12),
            )

            def predict():
                if cfg == 1:
                    return model(**values)
                return pipe.predict_noise_maybe_with_cfg(True, 3.0, positive, negative, cfg_normalize=False)

            if cfg > 1:
                from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

                pipe = Cosmos3OmniDiffusersPipeline.__new__(Cosmos3OmniDiffusersPipeline)
                torch.nn.Module.__init__(pipe)
                pipe.transformer = model
                pipe.dtype = torch.bfloat16
                pipe._cosmos3_branch_caches = {}
                positive = dict(values, _cosmos3_cache_key="cond")
                negative = dict(values, _cosmos3_cache_key="uncond", text_ids=torch.ones_like(values["text_ids"]))

            expected = []
            for step in range(3):
                with context(step):
                    if cfg > 1:
                        cond = pipe.predict_noise(**positive)
                        uncond = pipe.predict_noise(**negative)
                        assert not torch.equal(cond, uncond)
                        expected.append(uncond + 3.0 * (cond - uncond))
                    else:
                        expected.append(model(**values).clone())

            captures = 0
            calls = 0

            def backend(graph, inputs):
                nonlocal captures
                compiled = torch._inductor.compile(graph, inputs)
                captures += 1

                def execute(*args):
                    nonlocal calls
                    calls += 1
                    return compiled(*args)

                return execute

            runner = model._attention_strategy_runner
            if granularity != "eager":
                runner.compile(backend=backend, granularity=granularity)
            for request in range(2):
                model.reset_cache()
                if cfg > 1:
                    pipe._cosmos3_branch_caches = {}
                for step in range(3):
                    before = calls
                    runner.set_warmup(request == 0 and step == 0)
                    with context(step):
                        actual = predict()
                    if granularity != "eager":
                        assert calls > before
                    torch.testing.assert_close(actual, expected[step], atol=0.008, rtol=0.025)
                if request == 0:
                    warmed = captures
                else:
                    assert captures == warmed
    finally:
        parallel_state.destroy_distributed_env()


@pytest.mark.parametrize("mode", ["tp", "ring"])
@pytest.mark.parametrize("granularity", ["regional", "full"])
@hardware_test(res={"cuda": "H100"}, num_cards=2)
def test_compiled_parallel_strategy(tmp_path, mode, granularity):
    torch.multiprocessing.spawn(_worker, args=(mode, granularity, f"file://{tmp_path / 'init'}"), nprocs=2)


@pytest.mark.parametrize("granularity", ["eager", "regional", "full"])
@hardware_test(res={"cuda": "H100"}, num_cards=4)
def test_cfg_ring_strategy(tmp_path, granularity):
    torch.multiprocessing.spawn(_worker, args=("cfg_ring", granularity, f"file://{tmp_path / 'init'}"), nprocs=4)
