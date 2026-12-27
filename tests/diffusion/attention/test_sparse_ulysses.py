# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-rank static and scheduled sparse attention on a tiny, checkpoint-free transformer."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.core_model]


def _check_parity(rank, device, patch, *, scheduled):
    from tests.helpers.attention_strategy import configure_strategy_test
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.flashinfer_attn import FlashInferSparseAdapter
    from vllm_omni.diffusion.attention.contracts import StrategyModelSupport
    from vllm_omni.diffusion.attention.layer import build_attention
    from vllm_omni.diffusion.attention.strategy import AttentionOperation, finalize_attention_strategy
    from vllm_omni.diffusion.compile import regionally_compile
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, DiffusionParallelConfig
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context
    from vllm_omni.diffusion.offloader.base import OffloadConfig
    from vllm_omni.diffusion.offloader.config import OffloadStrategy
    from vllm_omni.diffusion.offloader.layerwise_backend import LayerWiseOffloadBackend
    from vllm_omni.diffusion.offloader.sequential_backend import ModelLevelOffloadBackend, sequential_offload_component

    role = "test.self"
    common, steps = configure_strategy_test(patch, "cuda", role, parallel=True, use_flashinfer=True)
    if not scheduled:
        sparse = common["diffusion_attention_config"].presets["alternate"]
        common["diffusion_attention_config"] = AttentionConfig(default=sparse)
        steps = (0,)

    class Block(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.proj = torch.nn.Linear(128, 128, bias=False)
            self.attn = build_attention(
                num_heads=2,
                num_kv_heads=2,
                head_size=128,
                causal=False,
                softmax_scale=128**-0.5,
                role=role,
                prefix=f"blocks.{index}",
                operation=AttentionOperation(f"block.{index}", index, role, None, component="transformer"),
            )

        def forward(self, q, k, v, padding, layout):
            metadata = AttentionMetadata(joint_strategy="front", extra={"ulysses_sp_padding": padding})
            return self.attn.for_layout(layout)(q, k, self.proj(v), metadata)

    class Transformer(torch.nn.Module):
        _repeated_blocks = ["Block"]
        _layerwise_offload_blocks_attrs = ["blocks"]
        attention_strategy_support = StrategyModelSupport(ulysses=True)

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(0), Block(1)])
            finalize_attention_strategy(self)

        def forward(self, *args):
            return getattr(self, "_attention_strategy_runner", self.forward_with_attention_layout)(*args)

        def forward_with_attention_layout(self, q, k, v, padding, *, attention_layout=None):
            for block in self.blocks:
                v = block(q, k, v, padding, attention_layout)
            return v

    def context(config, step):
        return override_forward_context(
            ForwardContext(
                omni_diffusion_config=config,
                denoise_step_idx=step,
                total_denoise_steps=len(steps),
            )
        )

    def build(degree):
        config = SimpleNamespace(
            **common, num_gpus=degree, enforce_eager=True, diffusion_compile_granularity="regional"
        )
        config.parallel_config = DiffusionParallelConfig(ulysses_degree=degree, data_parallel_size=1)
        with set_current_diffusion_config(config), context(config, 0):
            return config, Transformer().to(device=device, dtype=torch.bfloat16).eval()

    reference_config, reference = build(1)
    config, model = build(2)
    model.load_state_dict(reference.state_dict())
    inputs, expected = {}, {}

    def shard(x):
        padded = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, x.shape[1] % 2))
        return padded.chunk(2, dim=1)[rank].contiguous()

    generator = torch.Generator(device=device).manual_seed(0)
    for length in (1024, 1089):
        tensors = [
            torch.randn(1, length, 2, 128, device=device, dtype=torch.bfloat16, generator=generator) for _ in range(3)
        ]
        padding = length % 2
        inputs[length] = (*map(shard, tensors), padding)
        for step in steps:
            with context(reference_config, step):
                expected[length, step] = shard(reference(*tensors, 0))
    del reference

    pipeline = torch.nn.Module()
    pipeline.transformer = model
    pipeline.text_encoder = torch.nn.Linear(1, 1)
    pipeline._dit_modules = ["transformer"]
    pipeline._encoder_modules = ["text_encoder"]
    pipeline._vae_modules = []
    pipeline._resident_modules = []
    if scheduled:
        offloader = LayerWiseOffloadBackend(OffloadConfig(strategy=OffloadStrategy.LAYER_WISE), device)
    else:
        offloader = ModelLevelOffloadBackend(OffloadConfig(strategy=OffloadStrategy.MODEL_LEVEL), device)

    sparse_calls = []
    execute = FlashInferSparseAdapter.execute

    def record(adapter, q, k, v, selection, scale, block_size):
        assert adapter.implementation == "fa2" and q.shape[2] == k.shape[2] == 1
        assert 0 < selection.indices.shape[-1] < (k.shape[1] + block_size[1] - 1) // block_size[1]
        sparse_calls.append(q.shape[1])
        return execute(adapter, q, k, v, selection, scale, block_size)

    patch.setattr(FlashInferSparseAdapter, "execute", record)
    graphs = []
    executions = []

    def backend(graph, args):
        compiled = torch._inductor.compile(graph, args)
        graphs.append(graph)

        def run(*args):
            executions.append(graph)
            return compiled(*args)

        return run

    offloader.enable(pipeline)
    try:
        assert offloader.enabled
        if scheduled:
            assert len(offloader._dit_hooks) == 2
        for phase in ("eager", "compile", "replay"):
            if phase == "compile":
                if scheduled:
                    model._attention_strategy_runner.compile(granularity="regional", backend=backend, dynamic=True)
                else:
                    regionally_compile(model, backend=backend, dynamic=True, fullgraph=False)
            before = len(graphs)
            for length, values in inputs.items():
                for step in steps:
                    sparse_calls.clear()
                    executions.clear()
                    lifecycle = nullcontext() if scheduled else sequential_offload_component(model)
                    with context(config, step), lifecycle:
                        actual = model(*values)
                    assert sparse_calls == [length] * (step if scheduled else 2), (phase, step, length, sparse_calls)
                    torch.testing.assert_close(actual, expected[length, step], atol=0.005, rtol=0.02)
                    if phase != "eager":
                        assert executions
                    if not scheduled:
                        assert all(p.device.type == "cpu" for p in model.parameters())
            if phase == "replay":
                assert len(graphs) == before
    finally:
        offloader.disable()
        torch._dynamo.reset()


@torch.inference_mode()
def _worker(rank, init_method):
    from tests.model_executor.helpers import bootstrap_vllm_layer_custom_op_modules

    bootstrap_vllm_layer_custom_op_modules()
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.platforms import current_omni_platform

    device = torch.device(f"cuda:{rank}")
    current_omni_platform.set_device(device)
    parallel_state.init_distributed_environment(
        world_size=2, rank=rank, local_rank=rank, distributed_init_method=init_method, backend="nccl"
    )
    try:
        parallel_state.initialize_model_parallel(sequence_parallel_size=2, ulysses_degree=2)
        with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cuda"))):
            for scheduled in (False, True):
                with pytest.MonkeyPatch.context() as patch:
                    _check_parity(rank, device, patch, scheduled=scheduled)
    finally:
        parallel_state.destroy_distributed_env()


@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_sparse_ulysses_parity_and_offload(tmp_path):
    torch.multiprocessing.spawn(_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)
