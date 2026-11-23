# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Regression tests for vllm-project/vllm-omni#5349 (P1): normal completion
goes through _free_request(), not finish_requests() (the external
abort/cancel entry point). Without a cleanup_receiver() call there,
_active_streams never releases on ordinary completion, so the bounded-K
window fills with stale entries after K completions.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TypedDict
from unittest.mock import MagicMock

import pytest
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_omni.config.model import OmniModelConfig
from vllm_omni.core.sched.window_policy import WindowOperation

# Imports must run in this order: vllm_omni applies patches to vllm.v1.request before
# Request / RequestStatus are bound in this module. Ruff isort would reorder them.
# isort: off
import vllm_omni  # noqa: F401 - import for side effects (patch vLLM)
from vllm.v1.request import Request, RequestStatus
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

# isort: on

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_scheduler(*, chunk_transfer_adapter=None) -> OmniARScheduler:
    """Minimal OmniARScheduler exercising _free_request()'s no-KV-transfer
    happy path."""
    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched._model_input_streams = {}
    sched._omits_kv_transfer_cache = {}
    sched._connector_finished = lambda request: (False, None)
    sched.encoder_cache_manager = MagicMock()
    sched.finished_req_ids = set()
    sched._new_prompt_len_snapshot = {}
    sched.finished_req_ids_dict = None
    sched._should_transfer_kv_for_request = lambda req_id: False
    sched._free_blocks = MagicMock()
    sched._free_input_coordinator_request = MagicMock()
    sched.chunk_transfer_adapter = chunk_transfer_adapter
    return sched


class _FakeFinishedRequest:
    """Not a SimpleNamespace: SimpleNamespace defines __eq__, which makes it
    unhashable, and _free_request() puts the request in a set."""

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id

    def is_finished(self) -> bool:
        return True


def _make_finished_request(request_id: str = "req-1"):
    return _FakeFinishedRequest(request_id)


def test_free_request_releases_chunk_transfer_adapter_receiver_state():
    adapter = MagicMock()
    sched = _make_scheduler(chunk_transfer_adapter=adapter)
    request = _make_finished_request("req-1")

    sched._free_request(request)

    adapter.cleanup_receiver.assert_called_once_with("req-1")


def test_free_request_is_safe_without_a_chunk_transfer_adapter():
    """Most stages have no chunk transfer adapter configured."""
    sched = _make_scheduler(chunk_transfer_adapter=None)
    request = _make_finished_request("req-1")

    sched._free_request(request)  # must not raise

    sched._free_input_coordinator_request.assert_called_once_with("req-1")


@pytest.mark.parametrize(
    ("num_spec_tokens", "async_chunk", "use_v2", "expected"),
    [(3, False, False, True), (0, False, False, False), (3, True, False, False), (3, False, True, False)],
)
def test_finished_speculative_history_survives_request_free_and_is_sent_once(
    num_spec_tokens, async_chunk, use_v2, expected
):
    sched = _make_scheduler()
    sched.num_spec_tokens = num_spec_tokens
    sched.use_v2_model_runner = use_v2
    sched.vllm_config = object.__new__(VllmConfig)
    sched.vllm_config.model_config = object.__new__(OmniModelConfig)
    sched.vllm_config.model_config.async_chunk = async_chunk
    sched._finished_req_output_token_ids = {}
    sched.requests = {}
    request = Request("req-1", [1, 2, 3], SamplingParams(max_tokens=2), pooling_params=None)
    request.append_output_token_ids([10, 99])
    request.status = RequestStatus.FINISHED_STOPPED

    sched._free_request(request)
    # The scheduler may release/reset the request before the next schedule.
    # The terminal snapshot must own its history, independent of that object.
    request.append_output_token_ids(42)
    base = SchedulerOutput.make_empty()
    base.finished_req_ids = sched.finished_req_ids.copy()
    output = sched._wrap_omni_scheduler_output(base)
    expected_ids = {"req-1": [10, 99]} if expected else {}
    assert output.finished_req_output_token_ids == expected_ids
    assert sched._finished_req_output_token_ids == {}
    restored = MsgpackDecoder().decode(MsgpackEncoder().encode(output))
    assert restored["finished_req_output_token_ids"] == expected_ids
    assert sched._wrap_omni_scheduler_output(base).finished_req_output_token_ids == {}

    if expected:
        # Reusing an ID must not replay the previous request's terminal history.
        replacement = Request("req-1", [4, 5], SamplingParams(max_tokens=1), pooling_params=None)
        replacement.append_output_token_ids(77)
        replacement.status = RequestStatus.FINISHED_LENGTH_CAPPED
        sched._free_request(replacement)
        assert sched._wrap_omni_scheduler_output(base).finished_req_output_token_ids == {"req-1": [77]}


@pytest.mark.parametrize("notify_client", [False, True])
def test_aborted_held_tokens_are_dropped_only_without_terminal_notification(notify_client):
    from collections import defaultdict

    sched = _make_scheduler()
    sched._held_token_ids = {"req-1": [11]}
    sched.finished_req_ids_dict = defaultdict(set) if notify_client else None
    request = _make_finished_request()
    request.status = RequestStatus.FINISHED_ABORTED
    request.client_index = 0

    sched._free_request(request)

    # Notified clients retain tokens until the terminal output flush.
    assert sched._held_token_ids == ({"req-1": [11]} if notify_client else {})


def test_window_operations_round_trip_in_order_on_a_finish_only_step():
    class WindowFields(TypedDict):
        discarded_req_ids: set[str]
        duplex_carry_ops: list[WindowOperation]

    base = SchedulerOutput.make_empty()
    base.finished_req_ids = {"old"}
    output = _make_scheduler()._wrap_omni_scheduler_output(base)
    output.discarded_req_ids = {"old"}
    output.duplex_carry_ops = [WindowOperation("keep", "s", "old"), WindowOperation("drop", "s")]
    decoded = MsgpackDecoder(WindowFields).decode(MsgpackEncoder().encode(output))
    assert decoded["discarded_req_ids"] == {"old"}
    assert decoded["duplex_carry_ops"] == output.duplex_carry_ops
    assert all(isinstance(op, WindowOperation) for op in decoded["duplex_carry_ops"])


def test_native_mooncake_finish_uses_confirmed_token_boundary() -> None:
    sched = _make_scheduler(chunk_transfer_adapter=None)
    sched.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector"))
    observed = {}

    def connector_finished(request):
        observed["status"] = request.status
        observed["num_computed_tokens"] = request.num_computed_tokens
        return True, None

    sched._connector_finished = connector_finished
    request = _make_finished_request("req-native")
    request.client_index = 0
    request.status = RequestStatus.FINISHED_STOPPED
    request.kv_transfer_params = {
        "do_remote_decode": True,
        "transfer_id": "xfer-req-native",
    }
    request.num_computed_tokens = 13
    request.num_output_placeholders = 1
    request.num_prompt_tokens = 10

    kv_params, _ = sched._free_request(request)

    assert observed == {
        "status": RequestStatus.FINISHED_LENGTH_CAPPED,
        "num_computed_tokens": 12,
    }
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.num_computed_tokens == 13
    assert kv_params == {
        "transfer_id": "xfer-req-native",
        "num_transfer_tokens": 12,
    }


def test_native_mooncake_recycles_ar_pages_in_physical_order() -> None:
    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector"))
    blocks = [SimpleNamespace(block_id=7), SimpleNamespace(block_id=2), SimpleNamespace(block_id=4)]
    sched.kv_cache_manager = SimpleNamespace(
        enable_caching=False,
        pop_blocks_for_free=MagicMock(return_value=blocks),
        block_pool=SimpleNamespace(free_blocks=MagicMock()),
    )
    sched.defer_block_free = False
    sched.processed_step_seq = 3
    request = SimpleNamespace(last_sched_seq=3)

    sched._free_request_blocks(request)

    sched.kv_cache_manager.block_pool.free_blocks.assert_called_once()
    freed = sched.kv_cache_manager.block_pool.free_blocks.call_args.args[0]
    assert [block.block_id for block in freed] == [2, 4, 7]


def test_native_mooncake_deferred_ar_pages_drain_in_physical_order() -> None:
    from collections import deque

    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector"))
    blocks = [SimpleNamespace(block_id=7), SimpleNamespace(block_id=2), SimpleNamespace(block_id=4)]
    sched.kv_cache_manager = SimpleNamespace(
        enable_caching=False,
        pop_blocks_for_free=MagicMock(return_value=blocks),
        block_pool=SimpleNamespace(free_blocks=MagicMock()),
    )
    sched.defer_block_free = True
    sched.processed_step_seq = 2
    sched.sched_step_seq = 3
    sched.deferred_frees = deque()
    request = SimpleNamespace(last_sched_seq=3)

    sched._free_request_blocks(request)
    assert [block.block_id for block in sched.deferred_frees[0][1]] == [7, 4, 2]

    sched.processed_step_seq = 3
    sched._drain_deferred_frees()
    freed = list(sched.kv_cache_manager.block_pool.free_blocks.call_args.args[0])
    assert [block.block_id for block in freed] == [2, 4, 7]


def _tagged_finished_request(request_id: str, final_stage_id: int) -> _FakeFinishedRequest:
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    from vllm_omni.engine.async_engine_utils import apply_omni_final_stage_metadata

    engine_request = EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    request = _make_finished_request(request_id)
    request.additional_information = apply_omni_final_stage_metadata(
        engine_request, final_stage_id=final_stage_id
    ).additional_information
    request.client_index = 0
    return request


@pytest.mark.parametrize(
    ("final_stage_id", "transfer_state"),
    [(0, "none"), (1, "none"), (1, "active"), (1, "waiting"), (1, "acked")],
    ids=["stage0-final", "new-transfer", "active-transfer", "waiting-extraction", "acked-transfer"],
)
def test_free_request_leaves_no_omits_kv_transfer_cache_entry(final_stage_id, transfer_state):
    """_free_request() reads the final-stage flags through the real
    _should_transfer_kv_for_request(), which re-caches them; the entry must
    still be gone once the request is freed, or a KV-sending AR stage keeps
    one entry per finished request."""
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    sched = _make_scheduler()
    del sched._should_transfer_kv_for_request  # use the real method
    sched._omni_kv_config = {"need_send_cache": True}
    sched.vllm_config = MagicMock(spec=VllmConfig, kv_transfer_config=None)
    sched.transfer_triggered_requests = set()
    sched.active_kv_transfers = set()
    sched.waiting_for_transfer_free = set()
    sched._kv_wait_start_ts = {}
    sched.requests_needing_kv_transfer = {}
    sched.kv_cache_manager = MagicMock(spec=KVCacheManager)
    sched.kv_cache_manager.get_block_ids.return_value = ([3, 5],)
    sched._get_confirmed_num_computed_tokens = lambda request: 4
    sched.requests = {}
    sched._free_blocks = MagicMock(side_effect=lambda request: sched.requests.pop(request.request_id))

    for i in range(8):
        request = _tagged_finished_request(f"req-{i}", final_stage_id)
        sched.requests[request.request_id] = request
        if transfer_state != "none":
            sched.transfer_triggered_requests.add(request.request_id)
        if transfer_state == "active":
            sched.active_kv_transfers.add(request.request_id)
        elif transfer_state == "waiting":
            sched.waiting_for_transfer_free.add(request.request_id)
        sched._free_request(request)
        assert request.request_id not in sched._omits_kv_transfer_cache

    if final_stage_id == 1 and transfer_state != "acked":
        # Blocks are held for KV extraction; the extraction ack frees them later.
        assert sched.waiting_for_transfer_free == {f"req-{i}" for i in range(8)}
        for req_id in sorted(sched.waiting_for_transfer_free):
            sched._free_blocks(sched.requests[req_id])
    assert sched.requests == {}
    assert sched._omits_kv_transfer_cache == {}
