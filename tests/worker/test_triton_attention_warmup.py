# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Startup warmup for the Triton unified-attention prefill kernel."""

from types import SimpleNamespace

import pytest

from vllm_omni.worker import triton_attention_warmup
from vllm_omni.worker.triton_attention_warmup import warm_up_triton_attention_prefill
from vllm_omni.worker.warmup import is_warmup_request

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Backend:
    def __init__(self, name):
        self._name = name

    def get_name(self):
        if self._name is None:
            raise NotImplementedError
        return self._name


def _worker(*backend_names, pooling=False, max_num_reqs=64, max_num_tokens=32768, max_model_len=32768):
    groups = [[SimpleNamespace(backend=_Backend(name)) for name in backend_names]]
    runner = SimpleNamespace(
        is_pooling_model=pooling,
        attn_groups=groups,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=max_model_len,
    )
    return SimpleNamespace(model_runner=runner)


@pytest.fixture
def steps(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group", lambda: SimpleNamespace(world_size=1), raising=False
    )
    monkeypatch.setattr(triton_attention_warmup, "_run_lone_prefill", lambda worker, n: calls.append(("lone", n)))
    monkeypatch.setattr(
        "vllm.model_executor.warmup.attention_warmup.mixed_batch_attention_warmup",
        lambda worker, num_tokens: calls.append(("mixed", num_tokens)),
    )
    return calls


@pytest.mark.parametrize(
    ("backends", "pooling", "expected"),
    [
        (("TRITON_ATTN",), False, True),
        (("FLASH_ATTN", "TRITON_ATTN"), False, True),
        (("FLASH_ATTN",), False, False),
        ((None,), False, False),
        (("TRITON_ATTN",), True, False),
    ],
    ids=["triton", "mixed-groups", "flash-attn", "unnamed-backend", "pooling"],
)
def test_runs_lone_then_mixed_prefill_only_for_triton_attention(steps, backends, pooling, expected):
    assert warm_up_triton_attention_prefill(_worker(*backends, pooling=pooling)) is expected
    # The lone prefill (num_seqs == 1) and the mixed step (num_seqs > 1) both
    # exceed the 8-token query limit of the 3D kernel path.
    assert steps == ([("lone", 16), ("mixed", 16)] if expected else [])


@pytest.mark.parametrize(
    ("max_num_reqs", "max_num_tokens", "expected"),
    [(64, 32768, True), (3, 32768, True), (2, 32768, True), (2, 65536, False), (1, 32768, False), (1, 8192, True)],
)
def test_skips_when_a_full_budget_dummy_request_could_pass_max_model_len(steps, max_num_reqs, max_num_tokens, expected):
    # Dummy runs reuse the warmup requests' slots and continue from their
    # computed tokens (BAGEL stage 0 with max_num_seqs=1 indexed RoPE position
    # 32783 of 32768 on a 32768-token dummy run).
    worker = _worker("TRITON_ATTN", max_num_reqs=max_num_reqs, max_num_tokens=max_num_tokens, max_model_len=32768)
    assert warm_up_triton_attention_prefill(worker) is expected
    assert bool(steps) is expected


def test_lone_prefill_request_is_an_omni_warmup_request():
    # Omni runners skip stage-input preprocessing only for warmup request ids.
    assert is_warmup_request(triton_attention_warmup.LONE_PREFILL_REQ_ID)


def test_lone_prefill_reserves_native_kv_cache_groups(monkeypatch):
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    from vllm.v1.worker import extensible_kv_cache
    from vllm.v1.worker.gpu import warmup

    groups = []
    for block_size in (8, 16):
        spec = AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.float16)
        groups.append(KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)}))
    disabled: list[bool] = []
    reservations = []
    outputs = []
    runner = SimpleNamespace(
        max_model_len=64,
        max_num_tokens=32,
        model_config=SimpleNamespace(get_vocab_size=lambda: 32),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=3,
            num_scheduled_spec_tokens=2,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
        model_state=SimpleNamespace(),
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        kv_connector=SimpleNamespace(set_disabled=disabled.append),
    )
    worker = SimpleNamespace(model_runner=runner, execute_model=None, sample_tokens=None)
    monkeypatch.setattr(extensible_kv_cache, "num_committable_kv_blocks", lambda _: 6)
    monkeypatch.setattr(extensible_kv_cache, "ensure_kv_cache_blocks", lambda _, n: reservations.append(n))
    monkeypatch.setattr(warmup, "_run_step", lambda _execute, _sample, output: outputs.append(output))

    triton_attention_warmup._run_lone_prefill(worker, 16)

    prefill, cleanup = outputs
    request = prefill.scheduled_new_reqs[0]
    assert request.block_ids == ([1, 2, 3], [4, 5])
    assert prefill.num_spec_tokens_to_schedule == 2
    assert cleanup.finished_req_ids == {request.req_id}
    assert reservations == [6]
    assert disabled == [True, False]
