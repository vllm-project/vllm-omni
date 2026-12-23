# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import time
from contextlib import nullcontext
from dataclasses import astuple
from datetime import timedelta
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.layers import mhc as shared_mhc
from vllm_omni.diffusion.models.magi2 import attention, layers, modeling_magi2, sampler_magi2, sinkhorn_check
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


@pytest.fixture
def pre_backend(monkeypatch):
    monkeypatch.setattr(layers, "npu", getattr(layers, "npu", None), raising=False)
    with patch.dict(sys.modules):
        sys.modules.setdefault("torch_npu", Mock())
        from vllm_omni.diffusion.models.magi2.layers.npu import mhc

    monkeypatch.setattr(modeling_magi2, "MHCHandler", mhc.MHCHandler)
    monkeypatch.setattr(mhc, "_FAILED_MHC_KERNELS", set())
    monkeypatch.setattr(mhc, "torch_npu", Mock(), raising=False)
    return mhc


def _pre_layer(enabled=True, modalities=1):
    layer = Magi2TransformerLayer.__new__(Magi2TransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config = Magi2PreviewConfig(hidden_size=16, npu=Magi2NpuOptions(mhc_pre=enabled, mhc_post=True))
    layer._init_mhc(num_modality=modalities)
    return layer


@pytest.mark.parametrize("enabled,modalities", [(False, 1), (True, 3), (True, 1)])
def test_ineligible_pre_uses_native_logits(pre_backend, enabled, modalities):
    layer = _pre_layer(enabled, modalities)
    handler = layer.mhc_handler
    assert handler.options.mhc_post
    assert (layer._fused_pre is not None) == (enabled and modalities == 1)
    streams = torch.empty(1, 4, 16)
    with patch.object(handler, "compute_logits") as native:
        assert layer._branch_logits(streams, "attn", None) is native.return_value
        native.assert_called_once()
    assert not handler._pre_projections
    pre_backend.torch_npu.npu_mhc_pre.assert_not_called()


@pytest.fixture
def pre_layer(pre_backend, monkeypatch):
    layer = _pre_layer()
    monkeypatch.setattr(layer.mhc_handler, "_can_use_pre", lambda _: True)
    monkeypatch.setattr(pre_backend, "is_contiguous_nd", lambda tensor: tensor.is_contiguous())
    return layer


@torch.no_grad()
def test_pre_operands_and_cache_lifetime(pre_backend, pre_layer):
    layer = pre_layer
    streams = torch.zeros(2, 4, 16, dtype=torch.bfloat16)
    vendor = pre_backend.torch_npu.npu_mhc_pre
    vendor.return_value = (torch.empty(2, 16), torch.empty(2, 4), torch.empty(2, 4, 4))
    for branch in ("attn", "mlp"):
        getattr(layer, f"mhc_phi_fused_{branch}").normal_()
        for index, name in enumerate(("pre", "post", "res")):
            getattr(layer, f"mhc_alpha_{name}_{branch}").fill_(index + 1)
            getattr(layer, f"mhc_bias_{name}_{branch}").fill_(index)
        for _ in range(2):
            assert layer._branch_logits(streams, branch, None).branch_input is vendor.return_value[0]
        _, phi, alpha, bias = vendor.call_args.args
        assert vendor.call_args_list[-2].args[1] is phi
        torch.testing.assert_close(phi, getattr(layer, f"mhc_phi_fused_{branch}").t())
        torch.testing.assert_close(alpha, torch.tensor([1.0, 2.0, 3.0]) * layer.mhc_handler.matmul_scale)
        torch.testing.assert_close(bias, torch.tensor([0.0] * 4 + [1.0] * 4 + [2.0] * 16))
        torch.testing.assert_close(vendor.call_args.kwargs["gamma"], (layer.mhc_norm.weight + 1).view(4, 16))
        assert vendor.call_args.kwargs["hc_eps"] == 0.0
    assert vendor.call_args_list[0].args[1] is not vendor.call_args_list[2].args[1]
    model = modeling_magi2.Magi2PreviewTransformer.__new__(modeling_magi2.Magi2PreviewTransformer)
    torch.nn.Module.__init__(model)
    model.block = torch.nn.Module()
    model.block.layers = torch.nn.ModuleList([layer])
    checkpoint = model.state_dict()
    checkpoint["block.layers.0.mhc_phi_fused_attn"] = torch.full_like(layer.mhc_phi_fused_attn, 3)
    model.load_weights(checkpoint.items())
    assert not layer.mhc_handler._pre_projections
    layer._branch_logits(streams, "attn", None)
    torch.testing.assert_close(vendor.call_args.args[1], layer.mhc_phi_fused_attn.t())
    layer.to("cpu")
    assert not layer.mhc_handler._pre_projections


@torch.no_grad()
def test_pre_rejects_unsupported_projection_before_vendor_call(pre_backend, pre_layer):
    layer = pre_layer
    layer.mhc_phi_fused_mlp = torch.nn.Parameter(layer.mhc_phi_fused_mlp.bfloat16())
    with patch.object(layer.mhc_handler, "compute_logits") as native:
        result = layer._branch_logits(torch.ones(1, 4, 16, dtype=torch.bfloat16), "mlp", None)
        assert result is native.return_value
    pre_backend.torch_npu.npu_mhc_pre.assert_not_called()
    assert not layer.mhc_handler._pre_projections


@torch.no_grad()
def test_pre_failure_and_oom(pre_backend, pre_layer, monkeypatch):
    layer = pre_layer
    vendor = pre_backend.torch_npu.npu_mhc_pre
    vendor.side_effect = [torch.OutOfMemoryError("out of memory"), RuntimeError("unsupported")]
    monkeypatch.setattr(
        pre_backend, "_cache_mhc_kernel_failure", lambda key, error: pre_backend._FAILED_MHC_KERNELS.add(key)
    )
    streams = torch.zeros(2, 4, 16, dtype=torch.bfloat16)
    with pytest.raises(torch.OutOfMemoryError):
        layer._branch_logits(streams, "attn", None)
    assert not pre_backend._FAILED_MHC_KERNELS
    with patch.object(layer.mhc_handler, "compute_logits") as native:
        assert layer._branch_logits(streams, "attn", None) is native.return_value
        assert layer._branch_logits(streams, "mlp", None) is native.return_value
    assert vendor.call_count == 2
    assert not layer.mhc_handler._pre_projections


@pytest.fixture
def post_case(pre_backend, monkeypatch):
    class MockStreams(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu", index=0)

    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *_: False)
    monkeypatch.setattr(pre_backend, "is_contiguous_nd", lambda t: t.is_contiguous())
    monkeypatch.setattr(shared_mhc, "_FAILED_MHC_KERNELS", pre_backend._FAILED_MHC_KERNELS)
    monkeypatch.setattr(shared_mhc, "_WARNED_MHC_KERNELS", set())
    handler = pre_backend.MHCHandler(4, 16)
    handler.options = Magi2NpuOptions(mhc_post=True)
    streams = torch.ones(2, 4, 16, dtype=torch.bfloat16).as_subclass(MockStreams)
    branch = torch.ones(2, 16, dtype=torch.bfloat16)
    post = torch.arange(8, dtype=torch.bfloat16).view(2, 4)
    residual = torch.arange(32, dtype=torch.bfloat16).view(2, 4, 4)
    return handler, (streams, branch, post, residual), pre_backend.torch_npu.npu_mhc_post


def test_post_operands_and_eligibility(post_case, pre_backend):
    handler, args, vendor = post_case
    streams, branch, post, residual = args
    assert handler.hyper_connect(*args) is vendor.return_value
    vendor.assert_called_once()
    x, matrix, output, coefficients = vendor.call_args.args
    assert x is streams and output is branch and matrix.is_contiguous()
    torch.testing.assert_close(matrix, residual.float().transpose(-2, -1))
    torch.testing.assert_close(coefficients, post.float())
    with patch.object(pre_backend.NativeMHCHandler, "hyper_connect") as native:
        for invalid in (post.float(), post[:, :3], post.t().contiguous().t()):
            assert handler.hyper_connect(streams, branch, invalid, residual) is native.return_value
        handler.options = Magi2NpuOptions()
        assert handler.hyper_connect(*args) is native.return_value
    vendor.assert_called_once()


def test_post_failure_cache_and_oom(post_case, pre_backend):
    handler, args, vendor = post_case
    vendor.side_effect = [torch.OutOfMemoryError("oom"), RuntimeError("unsupported")]
    with pytest.raises(torch.OutOfMemoryError):
        handler.hyper_connect(*args)
    assert not pre_backend._FAILED_MHC_KERNELS
    with patch.object(pre_backend.NativeMHCHandler, "hyper_connect") as native:
        for _ in range(2):
            assert handler.hyper_connect(*args) is native.return_value
        assert native.call_count == 2
    assert vendor.call_count == 2
    assert pre_backend._FAILED_MHC_KERNELS == {("npu", 0, "magi2_npu_op_mhc_post")}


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
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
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


def test_preview_option_combinations_and_precedence(monkeypatch):
    group = Magi2ParallelGroup(None, 1, 0)
    keys = (
        "MAGI2_NPU_MHC_PRE",
        "MAGI2_NPU_MHC_POST",
        "MAGI2_NPU_MHC_SINKHORN",
        "MAGI2_NPU_RMS_NORM_BF16",
        "MAGI2_ULYSSES_OVERLAP",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    assert _npu_options(_settings(), group, "cpu") == Magi2NpuOptions()
    for flags in product((False, True), repeat=6):
        for key, value in zip((*keys, "MAGI2_NORM_ROPE"), flags, strict=True):
            monkeypatch.setenv(key, str(int(value)))
        assert astuple(_npu_options(_settings(), group, "cpu")) == flags[:5]
    config = _settings(mhc_post="on")
    config.additional_config = {"mhc_pre": "off", "mhc_post": "off"}
    options = _npu_options(config, group, "cpu")
    assert not options.mhc_pre and options.mhc_post


@pytest.mark.parametrize("key,env", [("mhc_pre", "MAGI2_NPU_MHC_PRE"), ("sinkhorn", "MAGI2_NPU_MHC_SINKHORN")])
def test_allgather_dlo_rejects_incompatible_options(monkeypatch, key, env):
    group = Magi2ParallelGroup(None, 1, 0)
    monkeypatch.delenv("MAGI2_NPU_MHC_PRE", raising=False)
    monkeypatch.delenv("MAGI2_NPU_MHC_SINKHORN", raising=False)
    monkeypatch.setenv(env, "1")
    config = _settings(mhc_post=True)
    assert getattr(_npu_options(config, group, "cpu"), key)
    with pytest.raises(ValueError, match=f"AllGather DLO.*{env}=0"):
        _npu_options(config, group, "cpu", mmap_dlo=True)
    config.additional_config = {key: "off"}
    options = _npu_options(config, group, "cpu", mmap_dlo=True)
    assert not getattr(options, key) and options.mhc_post
    config.custom_pipeline_args[key] = True
    with pytest.raises(ValueError, match="AllGather DLO"):
        _npu_options(config, group, "cpu", mmap_dlo=True)
    config.custom_pipeline_args[key] = "invalid"
    with pytest.raises(ValueError, match=f"Invalid MAGI-2 boolean setting: {key}"):
        _npu_options(config, group, "cpu", mmap_dlo=True)


@pytest.mark.parametrize("dp,sp", [(4, 1), (2, 2)])
def test_dlo_sinkhorn_rejected_before_model_construction(monkeypatch, dp, sp):
    from vllm_omni.diffusion.models.magi2 import pipeline_magi2 as pipeline

    config = _settings(ulysses_degree=sp, sinkhorn=True, mhc_pre=False)
    config.model, config.dtype, config.revision = "preview", torch.bfloat16, None
    config.parallel_config.data_parallel_size = dp
    config.parallel_config.vae_patch_parallel_size = 1
    world = Magi2ParallelGroup(object(), 4, 0)
    replica = Magi2ParallelGroup(object(), sp, 0)
    offload = Mock(strategy=pipeline.OffloadStrategy.DISTRIBUTED_LAYER_WISE)
    offload.uses_allgather.return_value = True
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    monkeypatch.setattr(pipeline, "current_omni_platform", Mock(device_type="npu", is_npu=lambda: True))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", Mock())
    monkeypatch.setattr(pipeline, "_validate_native_topology", Mock())
    monkeypatch.setattr(pipeline, "_resolve_checkpoint_root", Mock())
    monkeypatch.setattr(pipeline, "offload_streams_blocks", Mock(return_value=True))
    monkeypatch.setattr(pipeline, "resolve_offload", Mock(return_value=offload))
    monkeypatch.setattr(pipeline, "get_magi2_replica_group", lambda size: world if size == 1 else replica)
    transformer = Mock()
    monkeypatch.setattr(modeling_magi2, "Magi2PreviewTransformer", transformer)

    def check_on_cpu(config, group, device, *, mmap_dlo):
        assert group is world and mmap_dlo
        return _npu_options(config, group, "cpu", mmap_dlo=mmap_dlo)

    def gather(outputs, local, group):
        assert group is world.group and len(outputs) == 4
        for output in outputs:
            output.copy_(local)

    monkeypatch.setattr(pipeline, "_npu_options", check_on_cpu)
    monkeypatch.setattr(dist, "all_gather", gather)
    with pytest.raises(ValueError, match="MAGI2_NPU_MHC_SINKHORN=0"):
        pipeline.Magi2Pipeline(config)
    transformer.assert_not_called()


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
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(mhc_pre="invalid" if rank else True), group, "cpu")
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(ulysses_overlap=True, ulysses_degree=rank + 1), group, "cpu")
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(mhc_pre=bool(rank)), group, "cpu", mmap_dlo=True)
    with pytest.raises(ValueError, match="AllGather DLO"):
        _npu_options(_settings(mhc_pre=True), group, "cpu", mmap_dlo=True)
    with pytest.raises(ValueError, match="agree"):
        _npu_options(_settings(mhc_pre=False, sinkhorn=bool(rank)), group, "cpu", mmap_dlo=True)
    with pytest.raises(ValueError, match="MAGI2_NPU_MHC_SINKHORN=0"):
        _npu_options(_settings(mhc_pre=False, sinkhorn=True), group, "cpu", mmap_dlo=True)
    opts = _npu_options(_settings(mhc_pre=False, sinkhorn=False), group, "cpu", mmap_dlo=True)
    assert not opts.mhc_pre and not opts.sinkhorn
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
