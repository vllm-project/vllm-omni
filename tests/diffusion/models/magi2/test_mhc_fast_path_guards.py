# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.magi2 import attention
from vllm_omni.diffusion.models.magi2.common_layers import SINKHORN_OP_MAX_EPSILON, sinkhorn_epsilon_supported
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2TransformerLayer
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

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


def test_disabled_mhc_does_not_allocate_buffers_or_projections(monkeypatch):
    monkeypatch.delenv("MAGI2_NPU_MHC_PRE", raising=False)
    monkeypatch.delenv("MAGI2_NPU_ADD_RMS_NORM_CAST", raising=False)
    with torch.device("meta"):
        layer = Magi2TransformerLayer.__new__(Magi2TransformerLayer)
        torch.nn.Module.__init__(layer)
        layer.config = Magi2PreviewConfig(hidden_size=16)
        layer._init_mhc(num_modality=1)
    assert layer.mhc_ones is None
    assert layer.mhc_phi_scaled_mlp is None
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
            patch.object(attention, "env_flag", return_value=True),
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
    monkeypatch.setenv("MAGI2_ULYSSES_OVERLAP_CHECK", "1")
    monkeypatch.setattr(attention, "_OVERLAP_VALIDATED", set())
    monkeypatch.setattr(attention, "_OVERLAP_BAD_LAYOUTS", set())
    monkeypatch.setattr(attention, "_overlap_layout", lambda *args, **kwargs: "layout")
    monkeypatch.setattr(attention, "_ulysses_packed_attention_plain", plain)
    monkeypatch.setattr(attention, "_ulysses_packed_attention_overlap", Mock(return_value=q))

    def run():
        return attention.ulysses_packed_attention_with_sink(q, q, q, None, [1], group=group)

    with pytest.raises(torch.OutOfMemoryError):
        run()
    assert not attention._OVERLAP_VALIDATED
    assert not attention._OVERLAP_BAD_LAYOUTS
    assert run() is reference
    assert ("layout" in attention._OVERLAP_BAD_LAYOUTS) is mismatch
    assert ("layout" in attention._OVERLAP_VALIDATED) is not mismatch
    assert run() is reference
    assert plain.call_count == (3 if mismatch else 2)


def _overlap_failure_worker(rank, rendezvous, stall):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    group = Magi2ParallelGroup(dist.group.WORLD, world_size=2, rank=rank)
    output = torch.ones(1)
    attention._OVERLAP_CHECK_TIMEOUT_S = 3.0
    assert attention._compare_overlap(lambda: output + rank, output, group)[1]

    def reference():
        if rank == 1:
            if stall:
                time.sleep(120)
            raise torch.OutOfMemoryError("reference failed")
        return output

    dist.barrier()
    attention._compare_overlap(reference, output, group)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("stall", [False, True])
def test_distributed_overlap_failure_retires_both_workers(tmp_path, stall):
    context = mp.get_context("spawn")
    workers = [
        context.Process(target=_overlap_failure_worker, args=(rank, (tmp_path / "ovl").as_uri(), stall))
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=90)
        assert workers[1].exitcode == (124 if stall else 70)
        assert workers[0].exitcode in (70, 124)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()
