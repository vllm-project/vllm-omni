# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen decode graphs preserve Ulysses hooks, prefix ownership and static head plans."""

import gc
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed import a2a_permute
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context
from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel
from vllm_omni.diffusion.models.qwen_image_21 import decode_graph
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import QwenImage21Transformer2DModel
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "H100"}, num_cards=2)]


def _worker(rank, init_method, mode):
    device = torch.device("cuda", rank)
    current_omni_platform.set_device(device)
    torch.set_num_threads(1)
    init_distributed_environment(world_size=2, rank=rank, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(ulysses_degree=2, sequence_parallel_size=2)
    try:
        config = OmniDiffusionConfig(
            enforce_eager=False,
            cuda_graph_persistent_decode=True,
            parallel_config=DiffusionParallelConfig(
                ulysses_degree=2, ulysses_a2a_backend="copy_engine", ulysses_overlap_chunks=mode
            ),
            diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="FLASH_ATTN")),
        )
        torch.manual_seed(81)
        with set_current_diffusion_config(config), set_forward_context(omni_diffusion_config=config):
            model = (
                QwenImage21Transformer2DModel(
                    config,
                    num_layers=8,
                    num_attention_heads=16,
                    attention_head_dim=64,
                    in_channels=4,
                    out_channels=4,
                    context_in_dim=8,
                    axes_dims_rope=(8, 28, 28),
                )
                .to(device=device, dtype=torch.bfloat16)
                .eval()
            )
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "norm" in name and parameter.ndim == 1:
                    parameter.fill_(1)
                else:
                    parameter.normal_(std=0.02)
        apply_sequence_parallel(model, SequenceParallelConfig(ulysses_degree=2), model._sp_plan)
        regionally_compile(model, backend="eager")
        manager = model._decode_graph_manager
        assert manager is not None and manager.eligible() and manager.sequence_parallel
        python_blocks = []
        hook = model.transformer_blocks[0].register_forward_pre_hook(lambda *_: python_blocks.append(1))

        def run(inputs, cache, use_graph=True):
            caller = torch.cuda.current_stream()
            with ExitStack() as stack, set_forward_context(omni_diffusion_config=config):
                if not use_graph:
                    stack.enter_context(patch.object(manager, "try_decode", return_value=None))
                ctx = get_forward_context()
                ctx.sp_plan_hooks_applied = True
                output = model(**inputs, kv_cache=cache, return_dict=False)[0]
                assert getattr(ctx, "_sp_shard_depth", 0) == 0
                assert not getattr(ctx, "_sp_equal_pad_stack", [])
            assert torch.cuda.current_stream() == caller
            return output

        with torch.inference_mode():
            for request, width in enumerate((64, 64, 128, 64)):
                rows = 64 * width
                cache: list[dict[str, dict[str, torch.Tensor]]] = [{} for _ in model.transformer_blocks]
                inputs = dict(
                    hidden_states=torch.randn(1, 64 + rows, 4, device=device, dtype=torch.bfloat16),
                    encoder_hidden_states=torch.randn(1, 4 + 16, 8, device=device, dtype=torch.bfloat16),
                    encoder_hidden_states_mask=None,
                    timestep=torch.ones(1, device=device, dtype=torch.bfloat16),
                    img_shapes=[[(1, 8, 8), (1, 64, width)]],
                    img_mask=torch.tensor([[False] * 4 + [True] * (16 + rows // 4)], device=device),
                )
                with torch.no_grad():
                    run(inputs, cache)
                    inputs["hidden_states"] = inputs["hidden_states"][:, -rows:].contiguous()
                    for step in range(16):
                        inputs["hidden_states"].mul_(0.99)
                        inputs["timestep"].mul_(0.9)
                        actual = run(inputs, cache).clone()
                    layout = tuple(inputs["img_shapes"][0])
                    entry = next((e for key, e in manager.entries.items() if key[3] == layout and e is not None))
                    assert entry.graph is not None and entry.replays > 1
                    assert entry.captures == 1 and entry.keep_alive
                    before = (len(python_blocks), entry.captures, entry.replays)
                    actual = run(inputs, cache).clone()
                    assert (len(python_blocks), entry.captures, entry.replays) == (before[0], before[1], before[2] + 1)
                expected = run(inputs, cache, use_graph=False)
                torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.005)
                assert torch.isfinite(actual).all()
                print(
                    f"Qwen SP2 graph mode={mode} rank={rank} request={request}: captures={entry.captures} replays={entry.replays}",
                    flush=True,
                )
                model._request_geometry_owner = None
                model.sequence_prepare._request_geometry = None
                del cache
                gc.collect()
                manager.release_idle_entries()
            manager.clear()
            constructor = decode_graph.QwenImage21DecodeGraphEntry

            def allocate(**kwargs):
                if rank == 1:
                    raise torch.OutOfMemoryError("injected SP graph allocation failure")
                return constructor(**kwargs)

            cache = [{} for _ in model.transformer_blocks]
            inputs["hidden_states"] = torch.randn(1, 64 + 4096, 4, device=device, dtype=torch.bfloat16)
            with patch.object(decode_graph, "QwenImage21DecodeGraphEntry", allocate):
                run(inputs, cache)
            assert list(manager.entries.values()) == [None]
            inputs["hidden_states"] = inputs["hidden_states"][:, -4096:].contiguous()
            output = run(inputs, cache)
            assert torch.isfinite(output).all()
        hook.remove()
    finally:
        a2a_permute.clear_a2a_permute_workspaces()
        destroy_distributed_env()


@pytest.mark.parametrize("mode", [0, 2, 4])
def test_sp_decode_graph_replay(tmp_path, monkeypatch, mode):
    if torch.accelerator.device_count() < 2:
        pytest.skip("Requires two scheduler-allocated GPUs")
    monkeypatch.setenv("VLLM_OMNI_PACKED_QKV", "1")
    torch.multiprocessing.spawn(_worker, args=(f"file://{tmp_path / 'init'}", mode), nprocs=2)
