# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend 950 checks for MAGI-2 packed head exchange and full-block attention."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import get_open_port
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler, ulysses_packed_attention_with_sink
from vllm_omni.diffusion.models.magi2.layers.npu.bsa_overlap import BSAOverlap, _stripe
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.platforms.npu import is_a5

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.fixture(autouse=True)
def require_a5():
    if not torch.npu.is_available() or not is_a5():
        pytest.skip("requires Ascend 950")


@hardware_test(res={"npu": "A5"}, num_cards=1)
def test_stripe_handles_padded_rows_and_partial_tiles():
    rows = 67
    source = torch.randn(rows, 26, 128).bfloat16().to("npu")
    x = source[:, 1:25]
    wire = x.new_empty((4 * rows, 5, 128))
    _stripe(x, wire, 1, 5)
    expected = x.view(rows, 4, 6, 128)[:, :, 1:].transpose(0, 1)
    assert torch.equal(wire.view_as(expected), expected)

    restored = torch.zeros_like(source)
    _stripe(restored[:, 1:25], wire, 1, 5, reverse=True)
    reference = torch.zeros_like(source)
    reference[:, 1:25].view(rows, 4, 6, 128)[:, :, 1:] = expected.transpose(0, 1)
    assert torch.equal(restored, reference)


@torch.inference_mode()
def _check_overlap(rank: int, port: int) -> None:
    torch.npu.set_device(rank)
    sizes = [76, 76, 76, 75]
    dist.init_process_group(
        "hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=len(sizes), timeout=timedelta(minutes=5)
    )
    try:
        group = Magi2ParallelGroup(dist.group.WORLD, len(sizes), rank)
        cu = torch.tensor([0, 37, sum(sizes)], dtype=torch.int32)
        varlen = VarlenHandler(cu, cu)
        sink = torch.linspace(0.0, 8.0, 24).view(1, 24).to("npu")
        rng = torch.Generator().manual_seed(19 + rank)
        q, k, v = torch.randn(sizes[rank], 3, 24, 128, generator=rng).bfloat16().to("npu").unbind(1)
        for widths in ((1, 4, 1), (1, 5)):
            runner = BSAOverlap(widths)
            ulysses_packed_attention_with_sink(q, k, v, varlen, sizes, group=group, sink=sink, overlap=runner)
            assert runner.exact is True

            value = -v
            reference = ulysses_packed_attention_with_sink(q, k, value, varlen, sizes, group=group, sink=sink)
            ops = torch.ops.mindiesd
            with patch.object(ops, "block_sparse_attention", wraps=ops.block_sparse_attention) as bsa:
                result = ulysses_packed_attention_with_sink(
                    q, k, value, varlen, sizes, group=group, sink=sink, overlap=runner
                )
            assert tuple(call.args[0].size(1) for call in bsa.call_args_list) == widths
            assert torch.equal(result, reference)
    finally:
        dist.destroy_process_group()


@hardware_test(res={"npu": "A5"}, num_cards=4)
def test_bsa_overlap_matches_uneven_ulysses(monkeypatch):
    if torch.npu.device_count() < 4:
        pytest.skip("requires four NPUs")
    pytest.importorskip("mindiesd.layers._custom_ops")
    monkeypatch.setenv("MAGI2_NPU_BSA", "1")
    torch.multiprocessing.spawn(_check_overlap, args=(get_open_port(),), nprocs=4)
