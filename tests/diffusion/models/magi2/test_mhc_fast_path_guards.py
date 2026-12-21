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

from vllm_omni.diffusion.models.magi2 import attention, sampler_magi2, sinkhorn_check
from vllm_omni.diffusion.models.magi2.common_layers import SINKHORN_OP_MAX_EPSILON, sinkhorn_epsilon_supported
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2NpuOptions, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2TransformerLayer
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import _npu_options
from vllm_omni.diffusion.models.magi2.sinkhorn_check import check_sinkhorn_step, sinkhorn_result_usable

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize(
    "epsilon, expected",
    [
        (float("nan"), False),
        (-1e-12, False),
        (0.0, True),
        (1e-12, True),
        (SINKHORN_OP_MAX_EPSILON, True),
        (2 * SINKHORN_OP_MAX_EPSILON, False),
        (float("inf"), False),
    ],
)
def test_sinkhorn_epsilon_gate(epsilon, expected):
    assert sinkhorn_epsilon_supported(epsilon) is expected


def test_disabled_pre_does_not_prepare_projections(monkeypatch):
    with torch.device("meta"):
        layer = Magi2TransformerLayer.__new__(Magi2TransformerLayer)
        torch.nn.Module.__init__(layer)
        layer.config = Magi2PreviewConfig(hidden_size=16)
        layer._init_mhc(num_modality=1)
    attempted = Mock(side_effect=AssertionError("PRE disabled"))
    monkeypatch.setattr(layer.mhc_handler, "try_pre_op", attempted, raising=False)
    for branch in ("attn", "mlp"):
        assert layer._try_mhc_pre_op(torch.empty(1, 4, 16), branch) is None
        assert not layer._mhc_pre_op_phi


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


def test_sinkhorn_pending_flag_has_one_host_read_and_resets_on_exception(monkeypatch):
    group = Magi2ParallelGroup(None, 1, 0)
    device = torch.device("cpu")
    bad = torch.tensor([float("nan")])
    good = torch.ones(1)
    reads = []
    item = torch.Tensor.item

    def read(tensor):
        reads.append(tensor.shape)
        return item(tensor)

    monkeypatch.setattr(torch.Tensor, "item", read)
    with check_sinkhorn_step(device, group):
        for _ in range(80):
            assert sinkhorn_result_usable(good)
        assert not reads
    assert len(reads) == 1
    with pytest.raises(ValueError, match="unrelated"):
        with check_sinkhorn_step(device, group):
            assert sinkhorn_result_usable(bad)
            raise ValueError("unrelated")
    assert not sinkhorn_result_usable(bad)


def _sinkhorn_failure_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
        with pytest.raises(FloatingPointError, match="non-finite"):
            with check_sinkhorn_step(torch.device("cpu"), group):
                if rank == 1:
                    assert sinkhorn_result_usable(torch.tensor([float("inf")]))
                    assert sinkhorn_result_usable(torch.ones(1))
        with check_sinkhorn_step(torch.device("cpu"), group):
            assert sinkhorn_result_usable(torch.ones(1))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_one_invalid_sinkhorn_rank_rejects_step_on_both_ranks(tmp_path):
    mp.spawn(_sinkhorn_failure_worker, args=((tmp_path / "sinkhorn").as_uri(),), nprocs=2)


def _sinkhorn_early_exit_worker(rank, rendezvous, voting, calls, failure):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
    reduce = dist.all_reduce

    def record_vote(*args, **kwargs):
        calls[rank] += 1
        voting.set()
        return reduce(*args, **kwargs)

    def fail_on_peer(stage):
        if rank == 1 and failure == stage:
            if not voting.wait(10):
                raise SystemExit(2)
            raise torch.OutOfMemoryError(stage)

    def pack(_):
        fail_on_peer("packing")
        return SimpleNamespace(model_args=(), output_layout=None)

    def forward():
        fail_on_peer("forward")
        return torch.ones(1)

    sampler = sampler_magi2.Magi2PreviewSampler(forward, SimpleNamespace(process_input=pack), sinkhorn_group=group)
    sampler.device = SimpleNamespace(type="npu")
    with (
        patch.object(dist, "all_reduce", record_vote),
        patch.object(sampler, "sinkhorn_enabled", True),
        patch.object(sampler_magi2, "check_sinkhorn_step", lambda _, g: check_sinkhorn_step(torch.device("cpu"), g)),
    ):
        sampler.forward(None)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("failure", ["packing", "forward"])
def test_sinkhorn_early_exit_retires_workers_without_recovery_vote(tmp_path, failure):
    context = mp.get_context("spawn")
    voting = context.Event()
    calls = context.Array("i", 2)
    workers = [
        context.Process(
            target=_sinkhorn_early_exit_worker, args=(rank, (tmp_path / "early").as_uri(), voting, calls, failure)
        )
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=45)
        assert [worker.exitcode for worker in workers] == [70, 70]
        assert list(calls) == [1, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()


@pytest.mark.parametrize("failure", ["setup", "forward", "vote"])
def test_sinkhorn_distributed_error_is_fatal(monkeypatch, failure):
    group = Magi2ParallelGroup(None, 2, 0)
    error = RuntimeError(failure)
    vote = Mock(side_effect=error if failure == "vote" else None)
    timer = Mock()
    monkeypatch.setattr(dist, "all_reduce", vote)
    monkeypatch.setattr(sinkhorn_check.threading, "Timer", timer)
    if failure == "setup":
        monkeypatch.setattr(torch, "zeros", Mock(side_effect=error))
    with pytest.raises(SystemExit) as exc:
        with check_sinkhorn_step(torch.device("cpu"), group):
            if failure == "forward":
                raise error
    assert exc.value.code == 70
    assert exc.value.__cause__ is error
    assert vote.call_count == int(failure == "vote")
    timer.return_value.start.assert_called_once()
    assert not sinkhorn_result_usable(torch.tensor([float("nan")]))


def test_sinkhorn_completed_vote_does_not_retire_worker(monkeypatch):
    group = Magi2ParallelGroup(None, 2, 0)
    vote = Mock()
    timer = Mock()
    monkeypatch.setattr(dist, "all_reduce", vote)
    monkeypatch.setattr(sinkhorn_check.threading, "Timer", timer)
    with pytest.raises(FloatingPointError, match="non-finite"):
        with check_sinkhorn_step(torch.device("cpu"), group):
            assert sinkhorn_result_usable(torch.tensor([float("nan")]))
    with check_sinkhorn_step(torch.device("cpu"), group):
        for _ in range(80):
            assert sinkhorn_result_usable(torch.ones(1))
    assert vote.call_count == 2
    timer.assert_not_called()


@pytest.mark.parametrize(("enabled", "world_size"), [(False, 2), (True, 1)])
def test_sampler_packing_failure_preserves_request_error(enabled, world_size):
    proxy = Mock()
    proxy.process_input.side_effect = torch.OutOfMemoryError("packing")
    model = Mock()
    group = Magi2ParallelGroup(None, world_size, 0)
    sampler = sampler_magi2.Magi2PreviewSampler(model, proxy, sinkhorn_group=group)
    sampler.device = SimpleNamespace(type="npu")
    with (
        patch.object(sampler, "sinkhorn_enabled", enabled),
        patch.object(
            sampler_magi2, "check_sinkhorn_step", side_effect=lambda _, g: check_sinkhorn_step(torch.device("cpu"), g)
        ) as guard,
        patch.object(dist, "all_reduce") as vote,
        pytest.raises(torch.OutOfMemoryError, match="packing"),
    ):
        sampler.forward(None)
    assert guard.call_count == int(enabled)
    model.assert_not_called()
    proxy.process_output.assert_not_called()
    vote.assert_not_called()


@pytest.mark.parametrize("failure", ["output_type", "unpacking"])
def test_sampler_output_failure_retires_distributed_worker(failure):
    proxy = Mock()
    proxy.process_input.return_value.model_args = ()
    proxy.process_output.side_effect = torch.OutOfMemoryError("unpacking")
    model = Mock(return_value=None if failure == "output_type" else torch.ones(1))
    group = Magi2ParallelGroup(None, 2, 0)
    sampler = sampler_magi2.Magi2PreviewSampler(model, proxy, sinkhorn_group=group)
    sampler.device = SimpleNamespace(type="npu")
    with (
        patch.object(sampler, "sinkhorn_enabled", True),
        patch.object(sampler_magi2, "check_sinkhorn_step", lambda _, g: check_sinkhorn_step(torch.device("cpu"), g)),
        patch.object(dist, "all_reduce") as vote,
        patch.object(sinkhorn_check.threading, "Timer"),
        pytest.raises(SystemExit) as exc,
    ):
        sampler.forward(None)
    assert exc.value.code == 70
    assert vote.call_count == proxy.process_output.call_count == int(failure == "unpacking")


def _settings(ulysses_degree=2, **flags):
    return SimpleNamespace(
        custom_pipeline_args=flags,
        additional_config={},
        parallel_config=SimpleNamespace(ulysses_degree=ulysses_degree),
    )


def test_npu_settings_are_fixed_at_startup(monkeypatch):
    group = Magi2ParallelGroup(None, 1, 0)
    monkeypatch.setenv("MAGI2_NPU_RMS_NORM_BF16", "1")
    monkeypatch.setenv("MAGI2_NPU_MHC_PRE", "1")
    monkeypatch.setenv("MAGI2_NPU_MHC_SINKHORN", "0")
    monkeypatch.setenv("MAGI2_ULYSSES_OVERLAP", "1")
    opts = _npu_options(_settings(mhc_post=True), group, "cpu")
    monkeypatch.setenv("MAGI2_ULYSSES_OVERLAP", "0")
    monkeypatch.setenv("MAGI2_NPU_MHC_PRE", "0")
    assert opts.mhc_pre and opts.mhc_post and opts.ulysses_overlap
    assert opts.rms_norm_bf16 and not opts.sinkhorn
    with pytest.raises(ValueError, match="sinkhorn"):
        _npu_options(_settings(sinkhorn="bad"), group, "cpu")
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


def _partial_worker(rank, rendezvous, cached, submitted, second_sent):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10))
    group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(sinkhorn=bool(rank)), group, "cpu")
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(ulysses_overlap=bool(rank)), group, "cpu")
    opts = _npu_options(_settings(ulysses_overlap=True, sinkhorn=False), group, "cpu")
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
def test_partial_exchange_terminates_without_sinkhorn(tmp_path, cached):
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


def test_mlp_input_passes_attention_post_result_to_mlp_pre():
    layer = Mock()
    streams, attention, gates, logits, dispatcher = (Mock() for _ in range(5))
    output = layer.attention.output.return_value
    connected = layer._connect.return_value
    mlp_logits = layer._branch_logits.return_value
    result = Magi2TransformerLayer._mlp_input(layer, streams, attention, gates, logits, dispatcher)
    layer.attention.output.assert_called_once_with(attention, gates, dispatcher)
    layer._connect.assert_called_once_with(streams, output, "attn", logits)
    layer._branch_logits.assert_called_once_with(connected, "mlp", dispatcher)
    layer._branch_input.assert_called_once_with(connected, "mlp", mlp_logits)
    assert result == (connected, mlp_logits, layer._branch_input.return_value)
