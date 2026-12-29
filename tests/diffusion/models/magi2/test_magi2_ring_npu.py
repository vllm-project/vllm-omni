# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU kernel-dispatch and parity tests for MAGI-2 ring attention."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A2"}, num_cards=1),
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def _npu(monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU")
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    torch.manual_seed(42)


class _LocalRingComm:
    def __init__(self, peers: list[torch.Tensor], rank: int) -> None:
        self._peers = peers
        self._rank = rank
        self._step = 0

    def send_recv(self, _tensor: torch.Tensor) -> torch.Tensor:
        self._step += 1
        return self._peers[(self._rank - self._step) % len(self._peers)]

    def commit(self) -> None:
        pass

    def wait(self) -> None:
        pass


@pytest.mark.parametrize(
    ("valid", "rank", "expected_fia_calls"),
    [(512, 0, 2), (384, 0, 2), (384, 1, 2), (192, 0, 1), (192, 1, 0)],
)
@torch.inference_mode()
def test_regional_ring_attention_uses_npu_fused_kernel(monkeypatch, valid, rank, expected_fia_calls):
    import torch_npu

    from vllm_omni.diffusion.distributed import comm as dist_comm
    from vllm_omni.diffusion.models.magi2 import attention_parallel, modeling
    from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

    per_rank = 256
    total = per_rank * 2
    q = torch.randn(total, 16, 128, device="npu", dtype=torch.bfloat16)
    k = torch.randn(total, 2, 128, device="npu", dtype=torch.bfloat16)
    v = torch.randn(total, 2, 128, device="npu", dtype=torch.bfloat16)
    sinks = torch.randn(16, device="npu", dtype=torch.float32)

    peers = [
        torch.stack((k[r * per_rank : (r + 1) * per_rank], v[r * per_rank : (r + 1) * per_rank]), dim=1)
        for r in range(2)
    ]
    monkeypatch.setattr(dist_comm, "RingComm", lambda _group: _LocalRingComm(peers, rank))
    monkeypatch.setattr(
        modeling,
        "_torch_attention_with_lse",
        lambda *args, **kwargs: pytest.fail("unexpected torch attention fallback"),
    )

    orig_fia = torch_npu.npu_fused_infer_attention_score_v2
    fia_calls = 0

    def spy_fia(*args, **kwargs):
        nonlocal fia_calls
        fia_calls += 1
        return orig_fia(*args, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_fused_infer_attention_score_v2", spy_fia)

    rows = slice(rank * per_rank, (rank + 1) * per_rank)
    outer = Magi2ParallelGroup(object(), 2, rank)
    layout = attention_parallel.BaseParallel(outer, Magi2ParallelGroup(None, 1, 0), outer=outer, ring=True)
    actual = attention_parallel._regional_attention(
        q[rows], k[rows], v[rows], sinks, valid, layout, modeling._attention_block
    )
    assert fia_calls == expected_fia_calls
    assert actual.dtype == torch.bfloat16
    assert actual.shape == (per_rank, 16, 128)

    monkeypatch.setattr(torch_npu, "npu_fused_infer_attention_score_v2", orig_fia)
    expected = modeling.attention_with_sinks(q, k, v, sinks, valid)[rows]
    local = max(0, min(per_rank, valid - rank * per_rank))
    assert actual[local:].count_nonzero() == 0
    if expected_fia_calls <= 1:
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    else:
        rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
        assert rel_l2.item() < 5e-3
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@torch.inference_mode()
def test_regional_ring_attention_deterministic_fallback_on_npu(monkeypatch):
    import torch_npu

    from vllm_omni.diffusion.distributed import comm as dist_comm
    from vllm_omni.diffusion.models.magi2 import attention_parallel, modeling
    from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    per_rank = 64
    total = per_rank * 2
    valid = 96
    q = torch.randn(total, 16, 128, device="npu", dtype=torch.bfloat16)
    k = torch.randn(total, 2, 128, device="npu", dtype=torch.bfloat16)
    v = torch.randn(total, 2, 128, device="npu", dtype=torch.bfloat16)
    sinks = torch.randn(16, device="npu", dtype=torch.float32)

    peers = [
        torch.stack((k[r * per_rank : (r + 1) * per_rank], v[r * per_rank : (r + 1) * per_rank]), dim=1)
        for r in range(2)
    ]
    monkeypatch.setattr(dist_comm, "RingComm", lambda _group: _LocalRingComm(peers, 0))
    monkeypatch.setattr(
        torch_npu,
        "npu_fused_infer_attention_score_v2",
        lambda *args, **kwargs: pytest.fail("unexpected fused attention in deterministic mode"),
    )

    outer = Magi2ParallelGroup(object(), 2, 0)
    layout = attention_parallel.BaseParallel(outer, Magi2ParallelGroup(None, 1, 0), outer=outer, ring=True)
    actual = attention_parallel._regional_attention(
        q[:per_rank], k[:per_rank], v[:per_rank], sinks, valid, layout, modeling._attention_block
    )
    expected = modeling.attention_with_sinks(q, k, v, sinks, valid)[:per_rank]
    assert actual.dtype == torch.bfloat16
    rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
    assert rel_l2.item() < 5e-3
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
