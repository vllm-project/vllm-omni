# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the H3 request state and the opt-in result queue policy."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_omni.diffusion import h3_usp4 as h3_opt
from vllm_omni.diffusion.executor import multiproc_executor as mp

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_queue(monkeypatch, condition, *, enable=True, name="MiniMaxH3ImagePipeline", degree=4, npu=True, step=False):
    queue = SimpleNamespace(_spin_condition=condition)
    create = Mock(return_value=queue)
    monkeypatch.setattr(mp.MessageQueue, "create_from_handle", create)
    monkeypatch.setattr(mp, "current_omni_platform", SimpleNamespace(is_npu=lambda: npu))
    handle = object()
    executor = object.__new__(mp.MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        additional_config={"npu_h3_usp4": enable},
        model_class_name=name,
        num_gpus=4,
        step_execution=step,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, ulysses_degree=degree, sequence_parallel_size=degree),
    )
    result = executor._init_result_queue(handle)
    create.assert_called_once_with(handle, 0)
    assert result is queue
    return result


@pytest.mark.parametrize(
    "options",
    [{"enable": False}, {"enable": "false"}, {"name": "OtherPipeline"}, {"degree": 2}, {"npu": False}, {"step": True}],
)
def test_non_target_keeps_wait(monkeypatch, options):
    wait = Mock()
    cond = SimpleNamespace(is_reader=True, busy_loop_s=1, wait=wait)
    _make_queue(monkeypatch, cond, **options)
    assert cond.busy_loop_s == 1 and cond.wait is wait


def test_unknown_wait_signature_is_unchanged(monkeypatch):
    def wait():
        raise AssertionError

    cond = SimpleNamespace(is_reader=True, busy_loop_s=1, wait=wait)
    _make_queue(monkeypatch, cond)
    assert cond.wait is wait and cond.busy_loop_s == 1


@pytest.mark.parametrize("timeout, expected", [(None, 2), (0, 0), (1, 1), (50, 2)])
def test_recheck_never_extends_deadline(monkeypatch, timeout, expected):
    wait = Mock()
    cond = SimpleNamespace(is_reader=True, busy_loop_s=1, wait=wait)
    _make_queue(monkeypatch, cond)
    assert cond.busy_loop_s == 0
    cond.wait(timeout_ms=timeout)
    wait.assert_called_once_with(timeout_ms=expected)


def test_recheck_propagates_cancel(monkeypatch):
    cond = SimpleNamespace(is_reader=True, busy_loop_s=1, wait=Mock(side_effect=RuntimeError("cancelled")))
    _make_queue(monkeypatch, cond)
    with pytest.raises(RuntimeError, match="cancelled"):
        cond.wait()


def test_missing_condition_is_safe(monkeypatch):
    assert _make_queue(monkeypatch, None)._spin_condition is None


def test_request_state_restored_after_exception():
    @h3_opt.scoped
    def run(model, fail):
        state = h3_opt.ACTIVE.get()
        if fail:
            state.rope["test"] = True
            raise RuntimeError("interrupted")
        return state

    enabled = SimpleNamespace(_h3_usp4_opt=True)
    assert run(SimpleNamespace(), False) is None
    with pytest.raises(RuntimeError, match="interrupted"):
        run(enabled, True)
    assert h3_opt.ACTIVE.get() is None
    a = run(enabled, False)
    b = run(enabled, False)
    assert a is not b and not a.rope and not b.rope
    assert h3_opt.ACTIVE.get() is None


def test_concurrent_request_state_isolation():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)

    @h3_opt.scoped
    def run(model, marker):
        state = h3_opt.ACTIVE.get()
        state.rope["request"] = marker
        barrier.wait(timeout=5)
        return h3_opt.ACTIVE.get().rope["request"]

    with ThreadPoolExecutor(2) as pool:
        enabled = SimpleNamespace(_h3_usp4_opt=True)
        futures = [pool.submit(run, enabled, marker) for marker in range(2)]
        assert [f.result() for f in futures] == [0, 1]
    assert h3_opt.ACTIVE.get() is None


@pytest.mark.parametrize("reader", [True, False])
def test_wait_can_be_cancelled_from_another_thread(monkeypatch, reader):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    waiting, cancelled = Event(), Event()

    def wait(timeout_ms=None):
        assert timeout_ms == (2 if reader else 100)
        waiting.set()
        assert cancelled.wait(5)
        raise RuntimeError("cancelled")

    cond = SimpleNamespace(is_reader=reader, busy_loop_s=1, wait=wait)
    _make_queue(monkeypatch, cond)
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(cond.wait, timeout_ms=100)
        assert waiting.wait(5)
        cancelled.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            task.result(timeout=5)


def test_projection_unsupported_shape_falls_back(monkeypatch):
    import sys

    import torch

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import prepare_usp4, try_fused_output

    op = Mock(side_effect=AssertionError("unexpected projection fusion"))
    npu = SimpleNamespace(get_device_name=lambda _: "Ascend910B3")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu, npu_all_to_all_matmul=op))
    weight = torch.nn.Parameter(torch.zeros(8, 8))
    block = SimpleNamespace(attn=SimpleNamespace(out_proj=SimpleNamespace(weight=weight)))
    assert not prepare_usp4([block], torch.device("cpu"))
    state = SimpleNamespace(rows=1108, weight=weight)
    assert try_fused_output(torch.zeros(1, 3, 14, 128), object(), state) is None
    op.assert_not_called()
