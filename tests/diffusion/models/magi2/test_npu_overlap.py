# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.magi2 import attention
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2NpuOptions
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _npu_options

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _settings(ulysses_degree=2, **flags):
    return SimpleNamespace(
        custom_pipeline_args=flags,
        additional_config={},
        parallel_config=SimpleNamespace(ulysses_degree=ulysses_degree),
    )


def test_npu_options_at_startup(monkeypatch):
    group = Magi2ParallelGroup(None, 1, 0)
    for key in ("MAGI2_NPU_RMS_NORM_BF16", "MAGI2_ULYSSES_OVERLAP"):
        monkeypatch.delenv(key, raising=False)
    assert _npu_options(_settings(), group, "cpu") == Magi2NpuOptions()
    monkeypatch.setenv("MAGI2_NPU_RMS_NORM_BF16", "1")
    monkeypatch.setenv("MAGI2_ULYSSES_OVERLAP", "1")
    options = _npu_options(_settings(), group, "cpu")
    config = _settings(ulysses_overlap=True)
    config.additional_config = {"rms_norm_bf16": "off", "ulysses_overlap": "off"}
    assert _npu_options(config, group, "cpu") == Magi2NpuOptions(ulysses_overlap=True)
    monkeypatch.setenv("MAGI2_ULYSSES_OVERLAP", "0")
    assert options == Magi2NpuOptions(rms_norm_bf16=True, ulysses_overlap=True)
    assert _npu_options(_settings(), group, "cpu") == Magi2NpuOptions(rms_norm_bf16=True)
    with pytest.raises(ValueError, match="rms_norm_bf16"):
        _npu_options(_settings(rms_norm_bf16="invalid"), group, "cpu")
    with pytest.raises(ValueError, match="ulysses_overlap"):
        _npu_options(_settings(ulysses_overlap="2"), group, "cpu")
    with pytest.raises(ValueError, match="ulysses_degree"):
        _npu_options(_settings(ulysses_degree=1, ulysses_overlap=True), group, "cpu")


@pytest.mark.parametrize("value", [None, "0", "1"])
def test_overlap_flag_selects_two_chunks_and_validates_once(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("MAGI2_ULYSSES_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("MAGI2_ULYSSES_OVERLAP", value)
    group = Magi2ParallelGroup(None, 1, 0)
    opts = _npu_options(_settings(), group, "cpu")
    q = torch.ones(1, 4, 2)
    plain = Mock(return_value=q)
    overlap = Mock(return_value=q)
    layout = Mock(side_effect=lambda q, k, v, sizes, group, chunks, **kw: "layout" if chunks > 1 else None)
    monkeypatch.setattr(attention, "_overlap_layout", layout)
    monkeypatch.setattr(attention, "_OVERLAP_VALIDATED", set())
    monkeypatch.setattr(attention, "_OVERLAP_BAD_LAYOUTS", set())
    monkeypatch.setattr(attention, "_ulysses_packed_attention_plain", plain)
    monkeypatch.setattr(attention, "_ulysses_packed_attention_overlap", overlap)
    for _ in range(2):
        attention.ulysses_packed_attention_with_sink(q, q, q, None, [1], group=group, options=opts)
    enabled = value == "1"
    assert layout.call_args.args[5] == (2 if enabled else 1)
    assert plain.call_count == (1 if enabled else 2)
    assert overlap.call_count == (2 if enabled else 0)
    if enabled:
        assert overlap.call_args.kwargs["chunks"] == 2


def _check_ccu_failure(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        group = Magi2ParallelGroup(dist.group.WORLD, world_size=2, rank=rank)
        device = torch.device("cpu")
        with (
            patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True),
            patch.object(attention, "_ccu_options") as options,
            patch.object(dist, "new_group") as create,
            patch.object(attention, "_CCU_GROUPS", {}),
        ):
            if rank == 1:
                options.side_effect = RuntimeError("options unavailable")
            assert attention._ccu_alltoall_group(group, device) is group.group
            create.assert_not_called()

            attention._CCU_GROUPS.clear()
            options.side_effect = None
            if rank == 1:
                create.side_effect = RuntimeError("group failed")
            with pytest.raises(RuntimeError, match="CCU group creation failed"):
                attention._ccu_alltoall_group(group, device)
            assert not attention._CCU_GROUPS

            create.side_effect = None
            assert attention._ccu_alltoall_group(group, device) is create.return_value
            assert attention._ccu_alltoall_group(group, device) is create.return_value
            assert create.call_count == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_ccu_one_rank_setup_failure(tmp_path):
    mp.spawn(_check_ccu_failure, args=((tmp_path / "ccu").as_uri(),), nprocs=2)


@pytest.mark.parametrize("mismatch", [True, False])
def test_overlap_reference_failure_retries(monkeypatch, mismatch):
    group = Magi2ParallelGroup(None, world_size=1, rank=0)
    q = torch.ones(1, 1, 1)
    reference = torch.zeros_like(q) if mismatch else q
    plain = Mock(side_effect=[torch.OutOfMemoryError(), reference, reference])
    monkeypatch.setattr(attention, "_OVERLAP_VALIDATED", set())
    monkeypatch.setattr(attention, "_OVERLAP_BAD_LAYOUTS", set())
    monkeypatch.setattr(attention, "_overlap_layout", lambda *args, **kwargs: "layout")
    monkeypatch.setattr(attention, "_ulysses_packed_attention_plain", plain)
    monkeypatch.setattr(attention, "_ulysses_packed_attention_overlap", Mock(return_value=q))

    def run():
        return attention.ulysses_packed_attention_with_sink(
            q, q, q, None, [1], group=group, options=Magi2NpuOptions(ulysses_overlap=True)
        )

    with pytest.raises(torch.OutOfMemoryError):
        run()
    assert not attention._OVERLAP_VALIDATED
    assert not attention._OVERLAP_BAD_LAYOUTS
    assert run() is reference
    assert ("layout" in attention._OVERLAP_BAD_LAYOUTS) is mismatch
    assert ("layout" in attention._OVERLAP_VALIDATED) is not mismatch
    assert run() is reference
    assert plain.call_count == (3 if mismatch else 2)


def _overlap_failure_worker(rank, rendezvous, failure):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    group = Magi2ParallelGroup(dist.group.WORLD, world_size=2, rank=rank)
    output = torch.ones(1, 1, 1)
    attention._OVERLAP_CHECK_TIMEOUT_S = 3.0
    attention._overlap_layout = lambda *args, **kwargs: "layout"
    vote = attention._overlap_mismatch_agreed

    def overlap(*args, **kwargs):
        if failure == "exchange":
            if rank == 1:
                time.sleep(120)
            dist.barrier()
        return output

    def reference(*args, **kwargs):
        if rank == 1 and failure == "reference":
            raise torch.OutOfMemoryError("reference failed")
        return output + rank

    def agree(*args):
        if rank == 1 and failure == "vote":
            raise RuntimeError("vote failed")
        return vote(*args)

    attention._ulysses_packed_attention_overlap = overlap
    attention._ulysses_packed_attention_plain = reference
    attention._overlap_mismatch_agreed = agree
    dist.barrier()
    result = attention.ulysses_packed_attention_with_sink(
        output, output, output, None, [1, 1], group=group, options=Magi2NpuOptions(ulysses_overlap=True)
    )
    assert failure == "mismatch"
    assert torch.equal(result, output + rank)
    assert "layout" in attention._OVERLAP_BAD_LAYOUTS
    assert "layout" not in attention._OVERLAP_VALIDATED
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("failure", ["exchange", "reference", "vote", "mismatch"])
def test_distributed_overlap_validation(tmp_path, failure):
    context = mp.get_context("spawn")
    workers = [
        context.Process(target=_overlap_failure_worker, args=(rank, (tmp_path / "ovl").as_uri(), failure))
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=90)
        if failure == "mismatch":
            assert [worker.exitcode for worker in workers] == [0, 0]
        else:
            assert workers[1].exitcode == (124 if failure == "exchange" else 70)
            assert workers[0].exitcode in (70, 124)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()


def _compare_exchange(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
    sizes = [3, 5]
    q = torch.arange(sizes[rank] * 8 * 2).view(-1, 8, 2).float() + 100 * rank
    sink = torch.arange(8).view(1, 8).float()

    def attend(q, k, v, varlen, *, softcap, sink, mxfp8):
        assert mxfp8 is quantized
        return q + 2 * k + 3 * v + sink.unsqueeze(-1)

    try:
        with (
            patch.object(attention, "_overlap_layout", return_value="uneven"),
            patch.object(attention, "_ccu_alltoall_group", return_value=group.group),
            patch.object(attention, "_get_side_stream", return_value=Mock()),
            patch.object(
                torch, "npu", SimpleNamespace(current_stream=Mock(), stream=lambda _: nullcontext()), create=True
            ),
            patch.object(torch.Tensor, "record_stream", lambda *_: None),
            patch.object(attention, "packed_attention_with_sink", side_effect=attend),
        ):
            for quantized in (False, True):
                result = attention.ulysses_packed_attention_with_sink(
                    q,
                    q + 1,
                    q + 2,
                    None,
                    sizes,
                    sink=sink,
                    group=group,
                    options=Magi2NpuOptions(ulysses_overlap=True),
                    mxfp8=quantized,
                )
                assert "uneven" in attention._OVERLAP_VALIDATED
                torch.testing.assert_close(result, 6 * q + 8 + sink.unsqueeze(-1), atol=0, rtol=0)
            assert len(attention._OVERLAP_VALIDATED) == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_overlap_preserves_uneven_splits_and_sink_heads(tmp_path):
    mp.spawn(_compare_exchange, args=((tmp_path / "uneven").as_uri(),), nprocs=2)


def _partial_worker(rank, rendezvous, cached, submitted, second_sent):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10))
    group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(rms_norm_bf16=bool(rank)), group, "cpu")
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(ulysses_overlap=bool(rank)), group, "cpu")
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(ulysses_overlap=True, ulysses_degree=rank + 1), group, "cpu")
    opts = _npu_options(_settings(ulysses_overlap=True), group, "cpu")
    q = torch.ones(1, 4, 2)
    cat = torch.cat
    exchange = dist.all_to_all_single

    def build(*args, **kwargs):
        if rank == 1 and submitted[rank] == 1:
            assert second_sent.wait(8)
            raise torch.OutOfMemoryError("chunk two")
        return cat(*args, **kwargs)

    def send(*args, **kwargs):
        result = exchange(*args, **kwargs)
        submitted[rank] += 1
        if rank == 0 and submitted[rank] == 2:
            second_sent.set()
        return result

    with (
        patch.object(attention, "_overlap_layout", return_value="layout"),
        patch.object(attention, "_OVERLAP_VALIDATED", {"layout"} if cached else set()),
        patch.object(attention, "_ccu_alltoall_group", return_value=group.group) as ccu_group,
        patch.object(attention, "_get_side_stream", return_value=Mock()),
        patch.object(torch, "npu", SimpleNamespace(current_stream=Mock(), stream=lambda _: nullcontext()), create=True),
        patch.object(torch.Tensor, "record_stream", lambda *_: None),
        patch.object(torch, "cat", side_effect=build),
        patch.object(dist, "all_to_all_single", side_effect=send),
        patch.object(attention, "packed_attention_with_sink", return_value=torch.ones(2, 1, 2)),
    ):
        try:
            attention.ulysses_packed_attention_with_sink(q, q, q, None, [1, 1], group=group, options=opts)
        finally:
            dist.destroy_process_group()
            ccu_group.assert_called_once_with(group, q.device)
    raise AssertionError("partial exchange must retire the worker")


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("cached", [False, True])
def test_partial_exchange_retires_worker(tmp_path, cached):
    ctx = mp.get_context("spawn")
    submitted = ctx.Array("i", 2)
    second_sent = ctx.Event()
    workers = [
        ctx.Process(target=_partial_worker, args=(r, (tmp_path / "partial").as_uri(), cached, submitted, second_sent))
        for r in range(2)
    ]
    for w in workers:
        w.start()
    try:
        deadline = time.monotonic() + 90
        for w in workers:
            w.join(timeout=max(0, deadline - time.monotonic()))
        assert [w.exitcode for w in workers] == [70, 70]
        assert submitted[:] == [2, 1]
    finally:
        for w in workers:
            if w.is_alive():
                w.kill()
                w.join()
