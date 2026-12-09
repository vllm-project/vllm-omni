# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check which SparSP failures a later call may retry."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.attention.sparsp import executor as executor_module
from vllm_omni.diffusion.attention.sparsp.config import SparSPSpec
from vllm_omni.diffusion.attention.sparsp.executor import SparseRingExecutor

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _executor() -> SparseRingExecutor:
    """Build a CPU executor without the CUDA streams or the SpargeAttn provider."""
    executor = SparseRingExecutor.__new__(SparseRingExecutor)
    executor.config = SparSPSpec(routing="selective_direct", demand_planner="manifest")
    executor.device, executor.cpu_group = torch.device("cpu"), None
    executor.heads, executor.dim, executor.world, executor.slots = 2, 64, 2, 1
    executor.compute = MagicMock()
    executor.tokens, executor.wire_dtype = 0, None
    executor._closed = executor._poisoned = False
    return executor


def _check_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        executor = _executor()
        with patch.object(executor_module, "current_omni_platform"):
            executor._buffers(64, torch.bfloat16)
            allocate = executor._allocate_buffers

            def allocate_then_fail(tokens, dtype):
                allocate(tokens, dtype)
                if rank == 1:
                    raise torch.OutOfMemoryError("injected")

            with patch.object(executor, "_allocate_buffers", allocate_then_fail):
                with pytest.raises(torch.OutOfMemoryError, match="injected" if rank == 1 else "another rank"):
                    executor._buffers(128, torch.bfloat16)
            # Returning to the earlier size must reallocate, not reuse buffers of the failed size.
            assert executor.tokens == 0 and not hasattr(executor, "partials")
            executor._buffers(64, torch.bfloat16)
            assert executor.tokens == 64 and executor.partials.shape == (2, 1, 2, 64, 64)
    finally:
        dist.destroy_process_group()


def test_one_rank_oom_fails_every_rank_and_can_be_retried(tmp_path):
    mp.spawn(_check_rank, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


@pytest.mark.parametrize(
    ("stage", "error", "retryable"),
    [
        ("_buffers", torch.OutOfMemoryError("injected"), True),
        ("_buffers", RuntimeError("injected"), False),
        ("_compute_input", torch.OutOfMemoryError("injected"), False),
    ],
    ids=["buffer-oom", "buffer-error", "later-oom"],
)
def test_only_a_buffer_oom_leaves_the_executor_usable(stage, error, retryable):
    executor = _executor()
    tensor = MagicMock(shape=(1, 64, 2, 64), dtype=torch.bfloat16)
    cuda = SimpleNamespace(current_stream=MagicMock(), stream=lambda _: nullcontext())
    with patch.object(executor_module.torch, "cuda", cuda), patch.object(executor, "_buffers"):
        with patch.object(executor, stage, side_effect=error), pytest.raises(type(error), match="injected"):
            executor(tensor, tensor, tensor, 1.0)
        # The second call either reaches the next stage or is refused up front.
        with patch.object(executor, "_compute_input", side_effect=LookupError("reached")):
            with pytest.raises(LookupError if retryable else RuntimeError, match="reached" if retryable else "restart"):
                executor(tensor, tensor, tensor, 1.0)
