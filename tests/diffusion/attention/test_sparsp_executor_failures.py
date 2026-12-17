# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check which SparSP failures a later call may retry and which end the worker."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.diffusion.attention.test_ring_ce_transport import _assert_ce_worker_group_exits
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
    executor._closed = False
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


def _call_with_failure(executor: SparseRingExecutor, stage: str, error: Exception) -> None:
    tensor = MagicMock(shape=(1, 64, 2, 64), dtype=torch.bfloat16)
    cuda = SimpleNamespace(current_stream=MagicMock(), stream=lambda _: nullcontext())
    with patch.object(executor_module.torch, "cuda", cuda), patch.object(executor, "_buffers"):
        with patch.object(executor, stage, side_effect=error):
            executor(tensor, tensor, tensor, 1.0)


def test_buffer_oom_leaves_the_executor_usable():
    executor = _executor()
    with patch.object(executor_module.os, "_exit", side_effect=AssertionError("worker exited")):
        with pytest.raises(torch.OutOfMemoryError, match="injected"):
            _call_with_failure(executor, "_buffers", torch.OutOfMemoryError("injected"))
    with patch.object(executor_module.os, "_exit", side_effect=SystemExit):
        with pytest.raises(SystemExit) as reached:
            _call_with_failure(executor, "_compute_input", LookupError("reached"))
    assert isinstance(reached.value.__context__, LookupError)


@pytest.mark.parametrize(
    ("stage", "error"),
    [
        ("_buffers", RuntimeError("injected")),
        ("_compute_input", torch.OutOfMemoryError("injected")),
        ("_compute_input", RuntimeError("injected")),
    ],
    ids=["buffer-error", "later-oom", "later-error"],
)
def test_other_failures_exit_the_worker(stage, error):
    with patch.object(executor_module.os, "_exit", side_effect=SystemExit) as exit_process:
        with pytest.raises(SystemExit):
            _call_with_failure(_executor(), stage, error)
    exit_process.assert_called_once_with(1)


def _run_failing_worker(marker: str) -> None:
    try:
        _call_with_failure(_executor(), "_compute_input", RuntimeError("rank-local failure after buffer allocation"))
    except Exception:
        Path(marker).write_text("worker caught the error and could accept another request")


def test_failure_after_allocation_marks_the_engine_dead(tmp_path, monkeypatch):
    ctx = mp.get_context("spawn")
    blocked = ctx.Event()
    marker = tmp_path / "reused_worker"
    failing = ctx.Process(target=_run_failing_worker, args=(str(marker),))
    peer = ctx.Process(target=blocked.wait, args=(60,))
    _assert_ce_worker_group_exits([peer, failing], 1, marker, monkeypatch, timeout=90)
