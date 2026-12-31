# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Regression tests for writing received KV cache into the local KV pool."""

from concurrent.futures import Future
from time import monotonic as monotonic_time
from time import sleep as real_sleep
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.distributed.omni_connectors.kv_transfer_manager as kv_transfer_manager_module
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    OmniKVCacheConfig,
    OmniKVTransferManager,
)
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _runner_with_kv_caches(kv_caches: list[object]) -> OmniARModelRunner:
    runner = object.__new__(OmniARModelRunner)
    runner._omni_kv_caches_for_transfer = kv_caches
    runner.cache_config = SimpleNamespace(block_size=4)
    return runner


def _received_kv(
    *,
    num_heads: int = 2,
    block_size: int = 4,
    head_dim: int = 4,
    seq_len: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    key_cache = torch.arange(
        seq_len * num_heads * head_dim,
        dtype=torch.float32,
    ).reshape(seq_len, num_heads, head_dim)
    value_cache = key_cache + 1000.0
    data = {
        "layer_blocks": {
            "key_cache": [key_cache],
            "value_cache": [value_cache],
        },
        "metadata": {"seq_len": seq_len, "block_size": block_size},
    }
    return key_cache, value_cache, data


def _expected_blocks(tensor: torch.Tensor, block_size: int) -> torch.Tensor:
    return tensor.reshape(tensor.shape[0] // block_size, block_size, *tensor.shape[1:])


def test_write_received_kv_into_packed_4d_cache():
    num_blocks = 3
    num_heads = 2
    block_size = 4
    head_dim = 4
    key_cache, _value_cache, data = _received_kv(
        num_heads=num_heads,
        block_size=block_size,
        head_dim=head_dim,
        seq_len=8,
    )
    packed_kv = torch.zeros(
        num_blocks,
        num_heads,
        block_size,
        2 * head_dim,
        dtype=torch.float32,
    )
    runner = _runner_with_kv_caches([packed_kv])

    assert runner._write_received_kv_to_cache("req-packed", data, prompt_block_ids=[1, 2]) == (True, None)

    expected_k = _expected_blocks(key_cache, block_size)
    expected_v = _expected_blocks(data["layer_blocks"]["value_cache"][0], block_size)
    for source_block, target_block in enumerate((1, 2)):
        target = packed_kv[target_block].transpose(0, 1)
        assert torch.equal(target[..., :head_dim], expected_k[source_block])
        assert torch.equal(target[..., head_dim:], expected_v[source_block])
    assert torch.count_nonzero(packed_kv[0]) == 0


def test_write_received_kv_into_dim2_5d_cache():
    num_blocks = 3
    num_heads = 2
    block_size = 4
    head_dim = 4
    key_cache, _value_cache, data = _received_kv(
        num_heads=num_heads,
        block_size=block_size,
        head_dim=head_dim,
        seq_len=8,
    )
    dim2_kv = torch.zeros(
        num_blocks,
        num_heads,
        2,
        block_size,
        head_dim,
        dtype=torch.float32,
    )
    runner = _runner_with_kv_caches([dim2_kv])

    assert runner._write_received_kv_to_cache("req-dim2", data, prompt_block_ids=[1, 2]) == (True, None)

    expected_k = _expected_blocks(key_cache, block_size)
    expected_v = _expected_blocks(data["layer_blocks"]["value_cache"][0], block_size)
    for source_block, target_block in enumerate((1, 2)):
        assert torch.equal(dim2_kv[target_block, :, 0], expected_k[source_block].permute(1, 0, 2))
        assert torch.equal(dim2_kv[target_block, :, 1], expected_v[source_block].permute(1, 0, 2))
    assert torch.count_nonzero(dim2_kv[0]) == 0


def test_write_received_kv_into_dim2_5d_cache_with_two_blocks():
    num_blocks = 2
    num_heads = 2
    block_size = 4
    head_dim = 4
    key_cache, _value_cache, data = _received_kv(
        num_heads=num_heads,
        block_size=block_size,
        head_dim=head_dim,
        seq_len=8,
    )
    dim2_kv = torch.zeros(
        num_blocks,
        num_heads,
        2,
        block_size,
        head_dim,
        dtype=torch.float32,
    )
    runner = _runner_with_kv_caches([dim2_kv])

    assert runner._write_received_kv_to_cache("req-dim2-two-blocks", data, prompt_block_ids=[0, 1]) == (True, None)

    expected_k = _expected_blocks(key_cache, block_size)
    expected_v = _expected_blocks(data["layer_blocks"]["value_cache"][0], block_size)
    for target_block in (0, 1):
        assert torch.equal(dim2_kv[target_block, :, 0], expected_k[target_block].permute(1, 0, 2))
        assert torch.equal(dim2_kv[target_block, :, 1], expected_v[target_block].permute(1, 0, 2))


def test_write_received_kv_into_dim2_4d_block_size_one_cache():
    num_blocks = 5
    num_heads = 2
    head_dim = 4
    key_cache, value_cache, data = _received_kv(
        num_heads=num_heads,
        block_size=1,
        head_dim=head_dim,
        seq_len=4,
    )
    dim2_kv = torch.zeros(
        num_blocks,
        num_heads,
        2,
        head_dim,
        dtype=torch.float32,
    )
    runner = _runner_with_kv_caches([dim2_kv])

    assert runner._write_received_kv_to_cache("req-dim2-4d", data, prompt_block_ids=[1, 2, 3, 4]) == (True, None)

    for source_block, target_block in enumerate((1, 2, 3, 4)):
        assert torch.equal(dim2_kv[target_block, :, 0], key_cache[source_block])
        assert torch.equal(dim2_kv[target_block, :, 1], value_cache[source_block])
    assert torch.count_nonzero(dim2_kv[0]) == 0


@pytest.mark.parametrize("layout", ["stacked_dim0", "stacked_dim1", "tuple", "list", "hnd_pair"])
def test_write_received_kv_preserves_existing_layouts(layout):
    num_blocks = 3
    num_heads = 2
    block_size = 4
    head_dim = 4
    key_cache, _value_cache, data = _received_kv(
        num_heads=num_heads,
        block_size=block_size,
        head_dim=head_dim,
        seq_len=8,
    )
    if layout == "stacked_dim0":
        cache = torch.zeros(2, num_blocks, block_size, num_heads, head_dim, dtype=torch.float32)
    elif layout == "stacked_dim1":
        cache = torch.zeros(num_blocks, 2, block_size, num_heads, head_dim, dtype=torch.float32)
    elif layout == "tuple":
        cache = (
            torch.zeros(num_blocks, block_size, num_heads, head_dim, dtype=torch.float32),
            torch.zeros(num_blocks, block_size, num_heads, head_dim, dtype=torch.float32),
        )
    elif layout == "list":
        cache = [
            torch.zeros(num_blocks, block_size, num_heads, head_dim, dtype=torch.float32),
            torch.zeros(num_blocks, block_size, num_heads, head_dim, dtype=torch.float32),
        ]
    else:
        cache = (
            torch.zeros(num_blocks, num_heads, block_size, head_dim, dtype=torch.float32),
            torch.zeros(num_blocks, num_heads, block_size, head_dim, dtype=torch.float32),
        )
    runner = _runner_with_kv_caches([cache])

    assert runner._write_received_kv_to_cache(f"req-{layout}", data, prompt_block_ids=[1, 2]) == (True, None)

    expected_k = _expected_blocks(key_cache, block_size)
    expected_v = _expected_blocks(data["layer_blocks"]["value_cache"][0], block_size)
    for source_block, target_block in enumerate((1, 2)):
        if layout == "stacked_dim0":
            assert torch.equal(cache[0, target_block], expected_k[source_block])
            assert torch.equal(cache[1, target_block], expected_v[source_block])
        elif layout == "stacked_dim1":
            assert torch.equal(cache[target_block, 0], expected_k[source_block])
            assert torch.equal(cache[target_block, 1], expected_v[source_block])
        elif layout in ("tuple", "list"):
            assert torch.equal(cache[0][target_block], expected_k[source_block])
            assert torch.equal(cache[1][target_block], expected_v[source_block])
        else:
            assert torch.equal(cache[0][target_block], expected_k[source_block].permute(1, 0, 2))
            assert torch.equal(cache[1][target_block], expected_v[source_block].permute(1, 0, 2))


def test_write_received_kv_into_hnd_stacked_cache():
    num_blocks = 3
    num_heads = 2
    block_size = 4
    head_dim = 4
    key_cache, _value_cache, data = _received_kv(
        num_heads=num_heads,
        block_size=block_size,
        head_dim=head_dim,
        seq_len=8,
    )
    hnd_kv = torch.zeros(
        2,
        num_blocks,
        num_heads,
        block_size,
        head_dim,
        dtype=torch.float32,
    )
    runner = _runner_with_kv_caches([hnd_kv])
    runner.cache_config.kv_cache_layout = "HND"
    runner.model_config = SimpleNamespace(get_num_kv_heads=lambda _parallel_config: num_heads)
    runner.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())

    assert runner._write_received_kv_to_cache("req-hnd", data, prompt_block_ids=[1, 2]) == (True, None)

    expected_k = _expected_blocks(key_cache, block_size)
    expected_v = _expected_blocks(data["layer_blocks"]["value_cache"][0], block_size)
    for source_block, target_block in enumerate((1, 2)):
        assert torch.equal(hnd_kv[0, target_block], expected_k[source_block].permute(1, 0, 2))
        assert torch.equal(hnd_kv[1, target_block], expected_v[source_block].permute(1, 0, 2))
    assert torch.count_nonzero(hnd_kv[:, 0]) == 0


def test_write_received_kv_hnd_rejects_ambiguous_head_major_shape():
    num_blocks = 2
    num_heads = 2
    block_size = 4
    head_dim = 4
    _key_cache, _value_cache, data = _received_kv(
        num_heads=num_heads,
        block_size=block_size,
        head_dim=head_dim,
        seq_len=8,
    )
    ambiguous_hnd_kv = torch.zeros(
        2,
        num_blocks,
        num_heads,
        block_size,
        head_dim,
        dtype=torch.float32,
    )
    runner = _runner_with_kv_caches([ambiguous_hnd_kv])
    runner.cache_config.kv_cache_layout = "HND"
    runner.model_config = SimpleNamespace(get_num_kv_heads=lambda _parallel_config: num_heads)
    runner.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace())

    assert runner._write_received_kv_to_cache("req-hnd-ambiguous", data, prompt_block_ids=[0, 1]) == (
        False,
        "unsupported_layout",
    )
    assert torch.count_nonzero(ambiguous_hnd_kv) == 0


@pytest.mark.parametrize("block_size", [2, 4])
def test_write_received_kv_rejects_dim2_4d_with_reason(block_size):
    num_blocks = 3
    num_heads = 2
    head_dim = 4
    cache = torch.zeros(num_blocks, num_heads, 2, head_dim, dtype=torch.float32)
    runner = _runner_with_kv_caches([cache])
    data = {
        "layer_blocks": {
            "key_cache": [torch.ones(4, num_heads, head_dim)],
            "value_cache": [torch.ones(4, num_heads, head_dim)],
        },
        "metadata": {"seq_len": 4, "block_size": block_size},
    }

    ok, reason = runner._write_received_kv_to_cache("req-dim2-4d", data, prompt_block_ids=[1, 2])

    assert ok is False
    assert reason == "unsupported_layout"
    assert torch.count_nonzero(cache) == 0


def test_write_received_kv_requires_matching_block_table():
    cache = torch.zeros(3, 2, 4, 12, dtype=torch.float32)
    runner = _runner_with_kv_caches([cache])
    _key_cache, _value_cache, data = _received_kv(num_heads=2, block_size=4, head_dim=6, seq_len=8)

    ok, reason = runner._write_received_kv_to_cache("req-no-block-table", data, prompt_block_ids=None)

    assert ok is False
    assert reason == "block_table_too_short"

    ok, reason = runner._write_received_kv_to_cache("req-short-block-table", data, prompt_block_ids=[1])

    assert ok is False
    assert reason == "block_table_too_short"
    assert torch.count_nonzero(cache) == 0


def test_write_received_kv_rejects_shape_mismatch_without_partial_write():
    cache = torch.zeros(3, 2, 2, 4, 12, dtype=torch.float32)
    runner = _runner_with_kv_caches([cache])
    _key_cache, _value_cache, data = _received_kv(num_heads=2, block_size=4, head_dim=6, seq_len=8)
    data["layer_blocks"]["value_cache"][0] = torch.ones(8, 3, 6)

    ok, reason = runner._write_received_kv_to_cache("req-mismatch", data, prompt_block_ids=[1, 2])

    assert ok is False
    assert reason == "shape_mismatch"
    assert torch.count_nonzero(cache) == 0


def test_write_received_kv_rejects_expected_prompt_length_mismatch():
    cache = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    runner = _runner_with_kv_caches([cache])
    _key_cache, _value_cache, data = _received_kv(num_heads=2, block_size=4, head_dim=4, seq_len=8)

    ok, reason = runner._write_received_kv_to_cache(
        "req-expected-mismatch",
        data,
        prompt_block_ids=[1, 2],
        expected_prompt_len=9,
    )

    assert ok is False
    assert reason == "seq_len_mismatch"
    assert torch.count_nonzero(cache) == 0


def test_write_received_kv_rejects_truncated_payload():
    cache = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    runner = _runner_with_kv_caches([cache])
    _key_cache, _value_cache, data = _received_kv(num_heads=2, block_size=4, head_dim=4, seq_len=8)
    data["layer_blocks"]["key_cache"][0] = torch.ones(7, 2, 4)
    data["layer_blocks"]["value_cache"][0] = torch.ones(7, 2, 4)

    ok, reason = runner._write_received_kv_to_cache("req-truncated", data, prompt_block_ids=[1, 2])

    assert ok is False
    assert reason == "truncated_kv"
    assert torch.count_nonzero(cache) == 0


def test_write_received_kv_rejects_overlong_payload():
    cache = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    runner = _runner_with_kv_caches([cache])
    _key_cache, _value_cache, data = _received_kv(num_heads=2, block_size=4, head_dim=4, seq_len=8)
    data["layer_blocks"]["key_cache"][0] = torch.ones(9, 2, 4)
    data["layer_blocks"]["value_cache"][0] = torch.ones(9, 2, 4)

    ok, reason = runner._write_received_kv_to_cache("req-overlong", data, prompt_block_ids=[1, 2])

    assert ok is False
    assert reason == "token_count_mismatch"
    assert torch.count_nonzero(cache) == 0


def test_handle_kv_receive_pre_enforces_expected_prompt_length():
    cache = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    _key_cache, _value_cache, data = _received_kv(num_heads=2, block_size=4, head_dim=4, seq_len=8)
    manager = _ReceiveManager((data, len(data["layer_blocks"]["key_cache"])))
    runner = _runner_for_receive([cache], manager)
    scheduler_output = _receive_scheduler_output("req", [[1, 2]])
    scheduler_output.pd_kv_expected_seq_lens = {"req": 9}

    ready, _pending, failed = runner._handle_kv_receive_pre(scheduler_output)

    assert ready == set()
    assert failed == {"req": "seq_len_mismatch"}
    assert "req" not in runner._kv_recv_req_ids
    assert torch.count_nonzero(cache) == 0


def test_cache_kv_block_ids_clears_finished_receive_ids():
    runner = object.__new__(OmniARModelRunner)
    runner._kv_req_block_ids = {"req": ((1, 2),)}
    runner._kv_recv_req_ids = {"req"}
    runner._pd_recv_started = {"req"}
    canceled = []
    runner.kv_transfer_manager = SimpleNamespace(cancel_pd_receive=canceled.append)
    scheduler_output = SimpleNamespace(
        finished_req_ids=["req"],
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
    )

    runner._cache_kv_block_ids(scheduler_output, set())

    assert "req" not in runner._kv_req_block_ids
    assert "req" not in runner._kv_recv_req_ids
    assert "req" not in runner._pd_recv_started
    assert canceled == ["req"]


def test_cache_kv_block_ids_clears_preempted_receive_ids():
    runner = object.__new__(OmniARModelRunner)
    runner._kv_req_block_ids = {"req": ((1, 2),)}
    runner._kv_recv_req_ids = {"req"}
    runner._pd_recv_started = {"req"}
    canceled = []
    runner.kv_transfer_manager = SimpleNamespace(cancel_pd_receive=lambda rid, **kwargs: canceled.append((rid, kwargs)))
    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        preempted_req_ids=["req"],
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
    )

    runner._cache_kv_block_ids(scheduler_output, set())

    assert "req" not in runner._kv_req_block_ids
    assert "req" not in runner._kv_recv_req_ids
    assert "req" not in runner._pd_recv_started
    assert canceled == [("req", {"retain_if_started": True})]


def test_cache_kv_block_ids_only_tracks_pd_receive_requests():
    runner = object.__new__(OmniARModelRunner)
    runner._kv_req_block_ids = {}
    runner._kv_recv_req_ids = set()
    runner._pd_recv_started = set()
    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        preempted_req_ids=(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="pd", block_ids=[[1, 2]]),
            SimpleNamespace(req_id="ordinary", block_ids=[[3, 4]]),
        ],
        scheduled_cached_reqs=None,
    )

    runner._cache_kv_block_ids(scheduler_output, {"pd"})

    assert runner._kv_req_block_ids == {"pd": ([1, 2],)}


def test_cache_kv_block_ids_ignores_non_pd_finished_requests():
    runner = object.__new__(OmniARModelRunner)
    runner._kv_req_block_ids = {"pd": ([1, 2],)}
    runner._kv_recv_req_ids = {"pd"}
    runner._pd_recv_started = {"pd"}
    canceled = []
    runner.kv_transfer_manager = SimpleNamespace(
        cancel_pd_receive=lambda *args, **kwargs: canceled.append((args, kwargs))
    )
    scheduler_output = SimpleNamespace(
        finished_req_ids=["ordinary"],
        preempted_req_ids=(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
    )

    runner._cache_kv_block_ids(scheduler_output, set())

    assert runner._kv_req_block_ids == {"pd": ([1, 2],)}
    assert runner._kv_recv_req_ids == {"pd"}
    assert runner._pd_recv_started == {"pd"}
    assert canceled == []


def _receive_scheduler_output(req_id: str, block_groups=None):
    if block_groups is None:
        block_ids = None
    else:
        block_ids = [list(group) for group in block_groups]
    return SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[SimpleNamespace(req_id=req_id, block_ids=block_ids)],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=[req_id],
        pd_receive_only_req_ids={req_id},
        num_scheduled_tokens={req_id: 1},
    )


def _runner_for_receive(kv_caches: list[object], manager) -> OmniARModelRunner:
    runner = object.__new__(OmniARModelRunner)
    runner._omni_kv_caches_for_transfer = kv_caches
    runner.cache_config = SimpleNamespace(block_size=4)
    runner._kv_req_block_ids = {}
    runner._kv_recv_req_ids = set()
    runner._pd_recv_started = set()
    runner._ensure_kv_transfer_manager = lambda: manager
    return runner


class _ReceiveManager:
    def __init__(self, outcome, *, need_recv_cache: bool = True):
        self.config = SimpleNamespace(need_recv_cache=need_recv_cache)
        self.outcome = outcome
        self.calls = 0
        self.futures = {}

    def start_pd_receive(self, req_id):
        self.calls += 1
        fut = Future()
        if isinstance(self.outcome, Exception):
            fut.set_exception(self.outcome)
        else:
            fut.set_result(self.outcome)
        self.futures[req_id] = fut

    def poll_pd_receive(self, req_id):
        fut = self.futures.get(req_id)
        if fut is None:
            return "missing", None, 0
        if not fut.done():
            return "pending", None, 0
        self.futures.pop(req_id, None)
        try:
            return "done", *fut.result()
        except Exception:
            return "failed", None, 0

    def cancel_pd_receive(self, req_id, **kwargs):
        self.futures.pop(req_id, None)


class _DeferredReceiveManager(_ReceiveManager):
    """Receive manager whose future stays pending until the test completes it."""

    def __init__(self):
        super().__init__((None, 0))
        self.config.strict_kv_layout = True

    def start_pd_receive(self, req_id):
        self.calls += 1
        if req_id not in self.futures:
            self.futures[req_id] = Future()

    def poll_pd_receive(self, req_id):
        fut = self.futures.get(req_id)
        if fut is None:
            return "missing", None, 0
        if not fut.done():
            return "pending", None, 0
        self.futures.pop(req_id, None)
        try:
            return "done", *fut.result()
        except Exception:
            return "failed", None, 0


def test_handle_kv_receive_pre_reports_ready_once():
    packed_kv = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    _key_cache, _value_cache, data = _received_kv()
    manager = _ReceiveManager((data, len(data["layer_blocks"]["key_cache"])))
    runner = _runner_for_receive([packed_kv], manager)
    scheduler_output = _receive_scheduler_output("req", [[1, 2]])

    ready, _pending, failed = runner._handle_kv_receive_pre(scheduler_output)

    assert ready == {"req"}
    assert failed == {}
    assert "req" in runner._kv_recv_req_ids
    assert manager.calls == 1

    ready, _pending, failed = runner._handle_kv_receive_pre(scheduler_output)

    assert ready == {"req"}
    assert failed == {}
    assert manager.calls == 1


class _NeverReadyConnector:
    def get(self, **kwargs):
        del kwargs
        return None


def test_handle_kv_receive_pre_reports_manager_timeout(monkeypatch):
    config = OmniKVCacheConfig(
        connector_config={"type": "mock"},
        from_stage="sender",
        stage_id="receiver",
        need_recv_cache=True,
        recv_timeout=0.05,
    )
    manager = OmniKVTransferManager(config)
    manager._connector = _NeverReadyConnector()

    now = {"value": 0.0}
    sleep_intervals = []

    monkeypatch.setattr(kv_transfer_manager_module.time, "time", lambda: now["value"])

    def _fake_sleep(interval: float) -> None:
        sleep_intervals.append(interval)
        now["value"] += interval

    monkeypatch.setattr(kv_transfer_manager_module.time, "sleep", _fake_sleep)

    cache = torch.zeros(3, 2, 2, 4, dtype=torch.float32)
    runner = _runner_for_receive([cache], manager)
    scheduler_output = _receive_scheduler_output("req", [[1, 2, 3, 4]])

    deadline = monotonic_time() + 5.0
    ready, pending, failed = set(), set(), {}
    while monotonic_time() < deadline:
        ready, pending, failed = runner._handle_kv_receive_pre(scheduler_output)
        if failed or ready:
            break
        real_sleep(0.01)

    assert ready == set()
    assert failed == {"req": "receive_empty"}
    assert not pending
    assert "req" not in runner._kv_recv_req_ids
    assert sleep_intervals == pytest.approx([0.01, 0.02, 0.04])


def test_handle_kv_receive_pre_writes_dim2_4d_block_size_one_cache():
    cache = torch.zeros(5, 2, 2, 4, dtype=torch.float32)
    key_cache, value_cache, data = _received_kv(
        num_heads=2,
        block_size=1,
        head_dim=4,
        seq_len=4,
    )
    manager = _ReceiveManager((data, len(data["layer_blocks"]["key_cache"])))
    runner = _runner_for_receive([cache], manager)

    ready, _pending, failed = runner._handle_kv_receive_pre(_receive_scheduler_output("req", [[1, 2, 3, 4]]))

    assert ready == {"req"}
    assert failed == {}
    assert "req" in runner._kv_recv_req_ids
    for source_block, target_block in enumerate((1, 2, 3, 4)):
        assert torch.equal(cache[target_block, :, 0], key_cache[source_block])
        assert torch.equal(cache[target_block, :, 1], value_cache[source_block])


@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [
        ("receive_error", "receive_failed"),
        ("receive_empty", "receive_empty"),
        ("missing_block_table", "missing_block_table"),
        ("unsupported_layout", "unsupported_layout"),
        ("manager_unavailable", "receive_unavailable"),
        ("receive_disabled", "receive_unavailable"),
    ],
)
def test_handle_kv_receive_pre_reports_failure_reason(case, expected_reason):
    _key_cache, _value_cache, data = _received_kv()
    cache = torch.zeros(3, 2, 2, 4, dtype=torch.float32) if case == "unsupported_layout" else None
    if cache is None:
        cache = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    if case == "receive_error":
        manager = _ReceiveManager(RuntimeError("store unavailable"))
    elif case == "receive_empty":
        manager = _ReceiveManager((None, 0))
    elif case == "manager_unavailable":
        manager = None
    elif case == "receive_disabled":
        manager = _ReceiveManager((data, 0), need_recv_cache=False)
    else:
        manager = _ReceiveManager((data, 0))
    runner = _runner_for_receive([cache], manager)
    block_groups = None if case == "missing_block_table" else [[1, 2]]

    ready, _pending, failed = runner._handle_kv_receive_pre(_receive_scheduler_output("req", block_groups))

    assert ready == set()
    assert failed == {"req": expected_reason}
    if manager is not None and case != "receive_disabled":
        assert manager.calls == 1


def test_execute_model_mixed_step_reports_unready_receive_failure(monkeypatch):
    cache = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    manager = _ReceiveManager((None, 0))
    runner = _runner_for_receive([cache], manager)
    runner.model = SimpleNamespace(flush_pending_metadata=None)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.execute_model_state = None
    runner._handle_kv_transfer_pre = lambda _scheduler_output: None
    runner._apply_hybrid_checkpoint_ops = lambda *args, **kwargs: None

    calls = []

    def _fake_super_execute_model(self, scheduler_output, *args, **kwargs):
        calls.append(scheduler_output)
        return SimpleNamespace(req_ids=["ordinary"], sampled_token_ids=[[2]])

    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", _fake_super_execute_model)

    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", block_ids=[[1, 2, 3, 4]]),
            SimpleNamespace(req_id="ordinary", block_ids=None),
        ],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=["req"],
        pd_receive_only_req_ids={"req"},
        num_scheduled_tokens={"req": 1, "ordinary": 1},
    )

    output = runner.execute_model(scheduler_output)

    assert len(calls) == 1
    forwarded = calls[0]
    assert forwarded.num_scheduled_tokens == {"ordinary": 1}
    assert forwarded.total_num_scheduled_tokens == 1
    assert [request.req_id for request in forwarded.scheduled_new_reqs] == ["ordinary"]
    assert not forwarded.requests_needing_kv_recv
    assert not forwarded.pd_receive_only_req_ids
    assert output.pd_kv_failed_req_ids == {"req": "receive_empty"}
    assert manager.calls == 1
    assert "req" not in runner._kv_recv_req_ids


def test_execute_model_mixed_step_polls_pending_receive_without_blocking_peer(monkeypatch):
    packed_kv = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    _key_cache, _value_cache, data = _received_kv()
    manager = _DeferredReceiveManager()
    runner = _runner_for_receive([packed_kv], manager)
    runner.model = SimpleNamespace(flush_pending_metadata=None)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.execute_model_state = None
    runner._handle_kv_transfer_pre = lambda _scheduler_output: None
    runner._apply_hybrid_checkpoint_ops = lambda *args, **kwargs: None

    calls = []

    def _fake_super_execute_model(self, scheduler_output, *args, **kwargs):
        calls.append(scheduler_output)
        return SimpleNamespace(
            req_ids=list(scheduler_output.num_scheduled_tokens),
            sampled_token_ids=[[1] for _ in scheduler_output.num_scheduled_tokens],
        )

    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", _fake_super_execute_model)

    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", block_ids=[[1, 2]]),
            SimpleNamespace(req_id="ordinary", block_ids=None),
        ],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=["req"],
        pd_receive_only_req_ids={"req"},
        num_scheduled_tokens={"req": 1, "ordinary": 1},
    )

    pending_output = runner.execute_model(scheduler_output)

    assert len(calls) == 1
    assert calls[0].num_scheduled_tokens == {"ordinary": 1}
    assert pending_output.pd_kv_pending_req_ids == {"req"}
    assert not getattr(pending_output, "pd_kv_ready_req_ids", None)
    assert manager.calls == 1

    manager.futures["req"].set_result((data, len(data["layer_blocks"]["key_cache"])))
    ready_output = runner.execute_model(scheduler_output)

    assert len(calls) == 2
    assert calls[1].num_scheduled_tokens == {"req": 1, "ordinary": 1}
    assert ready_output.pd_kv_ready_req_ids == {"req"}
    assert ready_output.pd_kv_forwarded_req_ids == {"req"}
    assert not getattr(ready_output, "pd_kv_pending_req_ids", None)
    assert manager.calls == 1


def test_execute_model_mixed_step_pending_ack_survives_sample_wrapping(monkeypatch):
    packed_kv = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    manager = _DeferredReceiveManager()
    runner = _runner_for_receive([packed_kv], manager)
    runner.model = SimpleNamespace(flush_pending_metadata=None)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.execute_model_state = None
    runner._handle_kv_transfer_pre = lambda _scheduler_output: None
    runner._apply_hybrid_checkpoint_ops = lambda *args, **kwargs: None

    def _fake_super_execute_model(self, scheduler_output, *args, **kwargs):
        return None

    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", _fake_super_execute_model)
    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", block_ids=[[1, 2]]),
            SimpleNamespace(req_id="ordinary", block_ids=None),
        ],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=["req"],
        pd_receive_only_req_ids={"req"},
        num_scheduled_tokens={"req": 1, "ordinary": 1},
    )

    assert runner.execute_model(scheduler_output) is None
    assert runner._pd_mixed_pending == {"req"}

    # The scheduler sees the materialized base output, not the async wrapper.
    base_output = SimpleNamespace()
    runner._apply_pd_mixed_acks(base_output)

    assert base_output.pd_kv_pending_req_ids == {"req"}
    assert runner._pd_mixed_pending is None


def test_execute_model_mixed_step_forwards_ready_receive(monkeypatch):
    packed_kv = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    _key_cache, _value_cache, data = _received_kv()
    manager = _ReceiveManager((data, len(data["layer_blocks"]["key_cache"])))
    runner = _runner_for_receive([packed_kv], manager)
    runner.model = SimpleNamespace(flush_pending_metadata=None)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.execute_model_state = None
    runner._handle_kv_transfer_pre = lambda _scheduler_output: None
    runner._apply_hybrid_checkpoint_ops = lambda *args, **kwargs: None

    calls = []

    def _fake_super_execute_model(self, scheduler_output, *args, **kwargs):
        calls.append(scheduler_output)
        return SimpleNamespace(req_ids=["req", "ordinary"], sampled_token_ids=[[1], [2]])

    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", _fake_super_execute_model)

    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", block_ids=[[1, 2]]),
            SimpleNamespace(req_id="ordinary", block_ids=None),
        ],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=["req"],
        pd_receive_only_req_ids={"req"},
        num_scheduled_tokens={"req": 1, "ordinary": 1},
    )

    output = runner.execute_model(scheduler_output)

    assert len(calls) == 1
    forwarded = calls[0]
    assert forwarded.num_scheduled_tokens == {"req": 1, "ordinary": 1}
    assert forwarded.pd_receive_only_req_ids == {"req"}
    assert forwarded.requests_needing_kv_recv == ["req"]
    assert output.pd_kv_ready_req_ids == {"req"}
    assert output.pd_kv_forwarded_req_ids == {"req"}
    assert not getattr(output, "pd_kv_failed_req_ids", None)
    assert "req" in runner._kv_recv_req_ids


def test_execute_model_receive_only_preserves_kv_extraction_ack(monkeypatch):
    packed_kv = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    _key_cache, _value_cache, data = _received_kv()
    manager = _ReceiveManager((data, len(data["layer_blocks"]["key_cache"])))
    runner = _runner_for_receive([packed_kv], manager)
    runner.model = SimpleNamespace(flush_pending_metadata=None)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.execute_model_state = None
    runner.finish_requests = lambda *_: None
    runner.free_states = lambda *_: None
    runner.add_requests = lambda *_: None
    runner.update_requests = lambda *_: None
    runner._handle_kv_transfer_pre = lambda _scheduler_output: setattr(runner, "_kv_extracted_req_ids", ["finished"])
    runner._apply_hybrid_checkpoint_ops = lambda *args, **kwargs: None

    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[SimpleNamespace(req_id="req", block_ids=[[1, 2]])],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=["req"],
        pd_receive_only_req_ids={"req"},
        num_scheduled_tokens={"req": 1},
        finished_requests_needing_kv_transfer={"finished": {}},
    )

    output = runner.execute_model(scheduler_output)

    assert output.pd_kv_ready_req_ids == {"req"}
    assert output.kv_extracted_req_ids == ["finished"]
    assert runner._kv_extracted_req_ids is None
    assert "req" in runner._kv_recv_req_ids


def test_execute_model_receive_only_uses_tp_aggregated_status(monkeypatch):
    packed_kv = torch.zeros(3, 2, 4, 8, dtype=torch.float32)
    _key_cache, _value_cache, data = _received_kv()
    manager = _ReceiveManager((data, len(data["layer_blocks"]["key_cache"])))
    runner = _runner_for_receive([packed_kv], manager)
    runner.model = SimpleNamespace(flush_pending_metadata=None)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.execute_model_state = None
    runner.finish_requests = lambda *_: None
    runner.free_states = lambda *_: None
    runner.add_requests = lambda *_: None
    runner.update_requests = lambda *_: None
    runner._handle_kv_transfer_pre = lambda _scheduler_output: None
    runner._apply_hybrid_checkpoint_ops = lambda *args, **kwargs: None

    def fake_collect(*, extracted, receive_only, ready, pending, failed):
        assert receive_only == {"req"}
        assert ready == {"req"}
        assert pending == set()
        return extracted, set(), set(), {"req": "tp_peer_failed"}

    runner._collect_pd_kv_status = fake_collect
    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[SimpleNamespace(req_id="req", block_ids=[[1, 2]])],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=["req"],
        pd_receive_only_req_ids={"req"},
        num_scheduled_tokens={"req": 1},
    )

    output = runner.execute_model(scheduler_output)

    assert output.pd_kv_ready_req_ids == set()
    assert output.pd_kv_failed_req_ids == {"req": "tp_peer_failed"}


def test_execute_model_sender_aggregates_extraction_ack_without_model_config_pd_role(monkeypatch):
    runner = _runner_for_receive([], None)
    runner.model = SimpleNamespace(flush_pending_metadata=None)
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.execute_model_state = None
    runner._handle_kv_transfer_pre = lambda _scheduler_output: setattr(runner, "_kv_extracted_req_ids", ["finished"])
    runner._apply_hybrid_checkpoint_ops = lambda *args, **kwargs: None
    collected = []

    def fake_collect(*, extracted, receive_only, ready, pending, failed):
        collected.append((extracted, receive_only, ready, pending, failed))
        return extracted, set(), set(), {}

    runner._collect_pd_kv_status = fake_collect
    monkeypatch.setattr(
        OmniGPUModelRunner,
        "execute_model",
        lambda self, scheduler_output, *args, **kwargs: SimpleNamespace(req_ids=[]),
    )
    scheduler_output = SimpleNamespace(
        finished_req_ids=(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        requests_needing_kv_recv=[],
        pd_receive_only_req_ids=set(),
        num_scheduled_tokens={},
        finished_requests_needing_kv_transfer={"finished": {}},
    )

    runner.execute_model(scheduler_output)

    assert collected == [(["finished"], set(), set(), set(), {})]
    assert runner._kv_extracted_req_ids == ["finished"]


def test_drop_pd_receive_rows_removes_unready_views():
    cached = SimpleNamespace(
        req_ids=["req", "ordinary"],
        new_token_ids=[[], []],
        new_block_ids=[None, None],
        num_computed_tokens=[1, 2],
        num_output_tokens=[0, 1],
        prompt_token_ids={"req": [1], "ordinary": [2]},
        additional_information={"req": {"bad": 1}, "ordinary": {"good": 2}},
    )
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req"), SimpleNamespace(req_id="ordinary")],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"req": 1, "ordinary": 1},
        total_num_scheduled_tokens=2,
        scheduled_spec_decode_tokens={"req": [1], "ordinary": []},
        scheduled_encoder_inputs={"req": [0], "ordinary": []},
        encoder_input_updates={"req": {"a": 1}, "ordinary": {"b": 2}},
        requests_needing_kv_recv=["req", "ordinary"],
        pd_kv_expected_seq_lens={"req": 1, "ordinary": 2},
        pd_receive_only_req_ids={"req"},
        data_plane_terminal_req_ids={"req"},
        input_terminal_req_ids={"req"},
        input_segment_finished_req_ids={"req"},
        resume_chunk_receivers={"req"},
        discarded_req_ids={"req"},
        finished_requests_needing_kv_transfer={"req": {}, "ordinary": {}},
        pending_input_registrations=[SimpleNamespace(request_id="req"), SimpleNamespace(request_id="ordinary")],
        pending_request_prewarms=[SimpleNamespace(request_id="req"), SimpleNamespace(request_id="ordinary")],
        chunk_commits=[SimpleNamespace(request_id="req"), SimpleNamespace(request_id="ordinary")],
        duplex_carry_ops=[SimpleNamespace(request_id="req"), SimpleNamespace(request_id="ordinary")],
        omni_checkpoint_ops=[SimpleNamespace(request_id="req"), SimpleNamespace(request_id="ordinary")],
    )

    filtered = OmniARModelRunner._drop_pd_receive_rows(scheduler_output, {"req"})

    assert [request.req_id for request in filtered.scheduled_new_reqs] == ["ordinary"]
    assert filtered.scheduled_cached_reqs.req_ids == ["ordinary"]
    assert filtered.scheduled_cached_reqs.new_token_ids == [[]]
    assert filtered.scheduled_cached_reqs.new_block_ids == [None]
    assert filtered.scheduled_cached_reqs.num_computed_tokens == [2]
    assert filtered.scheduled_cached_reqs.num_output_tokens == [1]
    assert filtered.scheduled_cached_reqs.prompt_token_ids == {"ordinary": [2]}
    assert filtered.scheduled_cached_reqs.additional_information == {"ordinary": {"good": 2}}
    assert filtered.num_scheduled_tokens == {"ordinary": 1}
    assert filtered.total_num_scheduled_tokens == 1
    assert filtered.scheduled_spec_decode_tokens == {"ordinary": []}
    assert filtered.scheduled_encoder_inputs == {"ordinary": []}
    assert filtered.encoder_input_updates == {"ordinary": {"b": 2}}
    assert filtered.requests_needing_kv_recv == ["ordinary"]
    assert filtered.pd_kv_expected_seq_lens == {"ordinary": 2}
    assert filtered.pd_receive_only_req_ids == set()
    assert filtered.data_plane_terminal_req_ids == set()
    assert filtered.input_terminal_req_ids == set()
    assert filtered.input_segment_finished_req_ids == set()
    assert filtered.resume_chunk_receivers == set()
    assert filtered.discarded_req_ids == set()
    assert filtered.finished_requests_needing_kv_transfer == {"ordinary": {}}
    assert [item.request_id for item in filtered.pending_input_registrations] == ["ordinary"]
    assert [item.request_id for item in filtered.pending_request_prewarms] == ["ordinary"]
    assert [item.request_id for item in filtered.chunk_commits] == ["ordinary"]
    assert [item.request_id for item in filtered.duplex_carry_ops] == ["ordinary"]
    assert [item.request_id for item in filtered.omni_checkpoint_ops] == ["ordinary"]
    assert scheduler_output.num_scheduled_tokens == {"req": 1, "ordinary": 1}


def test_drop_pd_receive_rows_keeps_empty_optional_cached_payload():
    # vLLM leaves new_token_ids empty when pipeline parallelism is disabled.
    cached = SimpleNamespace(
        req_ids=["req", "ordinary"],
        new_token_ids=[],
        new_block_ids=[None, None],
        num_computed_tokens=[1, 2],
        num_output_tokens=[0, 1],
    )
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"req": 1, "ordinary": 1},
        total_num_scheduled_tokens=2,
    )

    filtered = OmniARModelRunner._drop_pd_receive_rows(scheduler_output, {"req"})

    assert filtered.scheduled_cached_reqs.req_ids == ["ordinary"]
    assert filtered.scheduled_cached_reqs.new_token_ids == []
    assert filtered.scheduled_cached_reqs.new_block_ids == [None]
    assert filtered.scheduled_cached_reqs.num_computed_tokens == [2]
    assert filtered.scheduled_cached_reqs.num_output_tokens == [1]


def test_no_written_layers_does_not_raise_unbound_write_ids(monkeypatch):
    runner = _runner_with_kv_caches([])
    exception_calls = []
    monkeypatch.setattr(
        "vllm_omni.worker.omni_ar_model_runner.logger.exception",
        lambda *args, **kwargs: exception_calls.append(args),
    )
    data = {
        "layer_blocks": {"key_cache": [], "value_cache": []},
        "metadata": {"seq_len": 1, "block_size": 4},
    }

    assert runner._write_received_kv_to_cache("req-empty", data) == (False, "no_layers")
    assert exception_calls == []


def test_merge_pd_kv_status_requires_all_ranks_to_ack():
    extracted, ready, pending, failed = OmniARModelRunner._merge_pd_kv_status(
        [
            {
                "kv_extracted": ["req-a", "req-b"],
                "pd_kv_ready": ["req-a", "req-b", "req-d"],
                "pd_kv_pending": ["req-a"],
                "pd_kv_failed": {"req-c": "rank0_failure"},
            },
            {
                "kv_extracted": ["req-a"],
                "pd_kv_ready": ["req-a", "req-d"],
                "pd_kv_failed": {"req-b": "rank1_failure", "req-c": "rank1_failure"},
            },
        ]
    )

    assert extracted == ["req-a"]
    assert ready == {"req-d"}
    assert pending == {"req-a"}
    assert failed == {"req-b": "rank1_failure", "req-c": "rank0_failure"}


def test_collect_pd_kv_status_gathers_across_tp_ranks(monkeypatch):
    import vllm.distributed.parallel_state as parallel_state

    group = SimpleNamespace(world_size=2, cpu_group=object())
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    seen = {}

    def fake_all_gather_object(output, local, group=None):
        seen["group"] = group
        seen["local"] = local
        output[0] = local
        output[1] = {
            "kv_extracted": ["req"],
            "pd_kv_ready": [],
            "pd_kv_pending": [],
            "pd_kv_failed": {"req": "receive_failed"},
        }

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_object)
    runner = object.__new__(OmniARModelRunner)

    extracted, ready, pending, failed = runner._collect_pd_kv_status(
        extracted=["req"],
        receive_only={"req"},
        ready={"req"},
        pending=set(),
        failed={},
    )

    assert seen["group"] is group.cpu_group
    assert seen["local"] == {
        "kv_extracted": ["req"],
        "pd_kv_ready": ["req"],
        "pd_kv_pending": [],
        "pd_kv_failed": {},
    }
    assert extracted == ["req"]
    assert ready == set()
    assert pending == set()
    assert failed == {"req": "receive_failed"}


@pytest.mark.parametrize(
    "configured_strict,expected",
    [
        (False, (True, None)),
        (True, (False, "unsupported_layout")),
    ],
)
def test_receiver_layout_strictness_follows_transfer_manager(configured_strict, expected):
    # A packed block_size=2 cache is accepted by the legacy sender parser but
    # is deliberately ambiguous for Hunyuan's strict parser.
    cache = torch.zeros(2, 2, 2, 8, dtype=torch.float32)
    runner = _runner_with_kv_caches([cache])
    runner.kv_transfer_manager = SimpleNamespace(config=SimpleNamespace(strict_kv_layout=configured_strict))
    _key_cache, _value_cache, data = _received_kv(num_heads=2, block_size=2, head_dim=4, seq_len=4)

    assert runner._write_received_kv_to_cache("req-strict", data, prompt_block_ids=[0, 1]) == expected
