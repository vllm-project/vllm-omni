# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SchedulerStats throttling and drain reporting for Omni schedulers.

EngineCore steps again only while ``has_requests()`` is True, so a throttled
report on the step that drains a stage is never retried:
``vllm:num_requests_running``, ``vllm:num_requests_waiting`` and
``vllm:kv_cache_usage_perc`` would stay at their last busy values until new
work arrives. When a finished request keeps KV blocks for a stage handoff or an
upstream KV connector, stats must be taken after the step's frees.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from transformers import LlamaConfig

# vllm_omni must patch vllm.v1.request before Request is bound here.
# isort: off
import vllm_omni  # noqa: F401 - import for side effects (patch vLLM)
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm_omni.config import OmniModelConfig
from vllm_omni.core.sched import omni_scheduler_mixin
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.outputs import OmniModelRunnerOutput

# isort: on

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_BLOCK_SIZE = 4
_NUM_BLOCKS = 16


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_dir = tmp_path_factory.mktemp("tiny_llama")
    LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=64,
    ).save_pretrained(model_dir)
    return model_dir


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [1000.0]
    monkeypatch.setattr(omni_scheduler_mixin.time, "monotonic", lambda: now[0])
    return now


def _make_scheduler(
    model_dir: Path,
    *,
    hands_kv_to_next_stage: bool = False,
    max_num_seqs: int = 2,
    log_stats: bool = True,
) -> OmniARScheduler:
    model_config = ModelConfig(
        model=str(model_dir),
        skip_tokenizer_init=True,
        dtype="float16",
        max_model_len=64,
    )
    vllm_config = VllmConfig(
        model_config=OmniModelConfig.from_vllm_model_config(
            model_config,
            omni_kv_config={"need_send_cache": hands_kv_to_next_stage},
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=64,
            is_encoder_decoder=False,
        ),
        cache_config=CacheConfig(block_size=_BLOCK_SIZE, enable_prefix_caching=False),
    )
    vllm_config.cache_config.num_gpu_blocks = _NUM_BLOCKS
    register_all_kvcache_specs(vllm_config)
    kv_config = KVCacheConfig(
        num_blocks=_NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(block_size=_BLOCK_SIZE, num_kv_heads=2, head_size=32, dtype=torch.float16),
            )
        ],
    )
    return OmniARScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=_BLOCK_SIZE,
        log_stats=log_stats,
    )


def _request(
    request_id: str,
    *,
    prompt_token_ids: list[int] | None = None,
    max_tokens: int = 2,
    resumable: bool = False,
) -> Request:
    return Request(
        request_id,
        list(range(8)) if prompt_token_ids is None else prompt_token_ids,
        SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        None,
        resumable=resumable,
    )


def _connector() -> Mock:
    """An upstream KV connector that holds a finished request's blocks until they are sent."""
    connector = Mock(spec=KVConnectorBase_V1)
    connector.requires_kv_delivery = False
    connector.has_pending_block_frees.return_value = False
    connector.has_pending_push_work.return_value = False
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.request_finished.return_value = (True, None)
    connector.build_connector_meta.return_value = None
    connector.take_events.return_value = ()
    connector.get_kv_connector_stats.return_value = None
    return connector


def _output(
    req_ids: list[str] | None = None,
    *,
    kv_extracted_req_ids: list[str] | None = None,
    kv_connector_output: KVConnectorOutput | None = None,
) -> OmniModelRunnerOutput:
    ids = req_ids or []
    return OmniModelRunnerOutput(
        req_ids=ids,
        sampled_token_ids=[[1] for _ in ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=kv_connector_output,
        kv_extracted_req_ids=kv_extracted_req_ids,
    )


def _stats(outputs):
    reported = [out.scheduler_stats for out in outputs.values() if out.scheduler_stats is not None]
    assert len(reported) <= 1
    return reported[0] if reported else None


def _step(
    scheduler: OmniARScheduler,
    *,
    kv_extracted_req_ids: list[str] | None = None,
    kv_connector_output: KVConnectorOutput | None = None,
):
    scheduled = scheduler.schedule()
    req_ids = list(scheduled.num_scheduled_tokens)
    outputs = scheduler.update_from_output(
        scheduled,
        _output(
            req_ids,
            kv_extracted_req_ids=kv_extracted_req_ids,
            kv_connector_output=kv_connector_output,
        ),
    )
    return _stats(outputs)


def _run_until_finished(scheduler: OmniARScheduler, clock: list[float], request_id: str) -> Request:
    request = _request(request_id, max_tokens=3)
    scheduler.add_request(request)

    # Step 0: prefill. The first report is never throttled.
    prefill = _step(scheduler)
    assert prefill is not None and prefill.num_running_reqs == 1

    # Step 1: an ordinary decode step inside the window stays throttled.
    clock[0] += 0.1
    assert _step(scheduler) is None

    # Step 2: the request finishes but keeps its blocks, so the engine keeps stepping.
    clock[0] += 0.1
    _step(scheduler)
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert scheduler.has_requests()
    assert scheduler.kv_cache_manager.usage > 0
    return request


def _assert_idle_report(scheduler: OmniARScheduler, last) -> None:
    assert not scheduler.has_requests()
    assert scheduler.kv_cache_manager.usage == 0
    assert last is not None
    assert (last.num_running_reqs, last.num_waiting_reqs) == (0, 0)
    assert last.kv_cache_usage == 0


def test_busy_ticks_stay_throttled(tiny_model_dir: Path, clock: list[float]) -> None:
    scheduler = _make_scheduler(tiny_model_dir, max_num_seqs=1)
    assert scheduler._last_stats_time == 0.0
    scheduler.add_request(_request("req-1", max_tokens=4))
    scheduler.add_request(_request("req-2", max_tokens=4))

    first = _step(scheduler)
    assert first is not None and (first.num_running_reqs, first.num_waiting_reqs) == (1, 1)

    clock[0] += 0.2
    assert _step(scheduler) is None

    clock[0] += 1.0
    later = _step(scheduler)
    assert later is not None and (later.num_running_reqs, later.num_waiting_reqs) == (1, 1)


def test_drain_bypasses_throttle(tiny_model_dir: Path, clock: list[float]) -> None:
    scheduler = _make_scheduler(tiny_model_dir)
    scheduler.add_request(_request("req-drain", max_tokens=2))

    busy = _step(scheduler)
    assert busy is not None and busy.num_running_reqs == 1

    # Step 1 finishes the request; finished_req_ids keeps EngineCore stepping
    # once more to notify the worker.
    clock[0] += 0.2
    assert _step(scheduler) is None
    assert scheduler.has_requests()

    # Step 2 flushes finished_req_ids well inside the throttle window.
    clock[0] += 0.1
    idle = _step(scheduler)
    _assert_idle_report(scheduler, idle)


def test_draining_the_waiting_queue_bypasses_throttle(tiny_model_dir: Path, clock: list[float]) -> None:
    scheduler = _make_scheduler(tiny_model_dir)
    scheduler.add_request(_request("req-w1", max_tokens=2))
    scheduler.add_request(_request("req-w2", max_tokens=2))

    waiting = scheduler.make_stats()
    assert waiting is not None and waiting.num_waiting_reqs == 2

    clock[0] += 0.2
    scheduler.finish_requests(["req-w1", "req-w2"], RequestStatus.FINISHED_ABORTED)
    idle = _step(scheduler)
    _assert_idle_report(scheduler, idle)


def test_parked_streaming_session_flushes_running(tiny_model_dir: Path, clock: list[float]) -> None:
    scheduler = _make_scheduler(tiny_model_dir)
    session = _request("req-stream", max_tokens=2, resumable=True)
    scheduler.add_request(session)

    busy = _step(scheduler)
    assert busy is not None and busy.num_running_reqs == 1

    clock[0] += 0.3
    # The last session finishes its chunk and parks: upstream still counts it
    # in get_request_counts(), but EngineCore stops stepping.
    parked = _step(scheduler)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert not scheduler.has_requests()
    assert parked is not None and parked.num_running_reqs == 0


def test_session_ending_soon_after_parking_still_reports(tiny_model_dir: Path, clock: list[float]) -> None:
    scheduler = _make_scheduler(tiny_model_dir)
    session = _request("req-stream-end", max_tokens=2, resumable=True)
    scheduler.add_request(session)

    busy = _step(scheduler)
    assert busy is not None and busy.num_running_reqs == 1

    clock[0] += 1.5
    parked = _step(scheduler)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert parked is not None and parked.num_running_reqs == 0

    # The final chunk arrives, runs and ends inside the window that the parked
    # report opened, so none of its busy steps are reported.
    clock[0] += 0.1
    scheduler.add_request(_request("req-stream-end", prompt_token_ids=[9], max_tokens=2, resumable=True))
    session.resumable = False
    assert _step(scheduler) is None

    clock[0] += 0.1
    assert _step(scheduler) is None
    assert scheduler.has_requests()

    clock[0] += 0.1
    idle = _step(scheduler)
    _assert_idle_report(scheduler, idle)


def test_no_stats_when_disabled(tiny_model_dir: Path, clock: list[float]) -> None:
    scheduler = _make_scheduler(tiny_model_dir, log_stats=False)
    scheduler.add_request(_request("req-off", max_tokens=2))

    assert _step(scheduler) is None
    clock[0] += 0.2
    assert _step(scheduler) is None
    clock[0] += 0.1
    assert _step(scheduler) is None
    assert not scheduler.has_requests()


# 0.1 s: the freeing step falls inside the throttle window.
# 1.5 s: it falls outside, so it is reported either way and must not count the freed blocks.
@pytest.mark.parametrize("free_delay_s", [0.1, 1.5])
def test_last_step_reports_kv_freed_after_stage_handoff(
    tiny_model_dir: Path, clock: list[float], free_delay_s: float
) -> None:
    scheduler = _make_scheduler(tiny_model_dir, hands_kv_to_next_stage=True)
    request = _run_until_finished(scheduler, clock, "req-handoff")
    assert request.request_id in scheduler.waiting_for_transfer_free

    # Step 3: the runner acks the extraction and the blocks are freed.
    clock[0] += free_delay_s
    handoff = scheduler.schedule()
    assert request.request_id in scheduler.active_kv_transfers
    outputs = scheduler.update_from_output(handoff, _output(kv_extracted_req_ids=[request.request_id]))
    _assert_idle_report(scheduler, _stats(outputs))


@pytest.mark.parametrize("free_delay_s", [0.1, 1.5])
def test_last_step_reports_kv_freed_after_connector_send(
    tiny_model_dir: Path, clock: list[float], free_delay_s: float
) -> None:
    scheduler = _make_scheduler(tiny_model_dir, hands_kv_to_next_stage=False)
    scheduler.connector = _connector()
    request = _run_until_finished(scheduler, clock, "req-send")
    # Nothing is unfinished; only the connector's hold keeps the engine stepping.
    assert not scheduler.has_unfinished_requests()

    # Step 3: the worker reports the blocks sent and the scheduler frees them.
    clock[0] += free_delay_s
    sent = KVConnectorOutput(finished_sending={request.request_id})
    _assert_idle_report(scheduler, _step(scheduler, kv_connector_output=sent))
