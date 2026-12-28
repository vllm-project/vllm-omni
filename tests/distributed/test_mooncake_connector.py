# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joint KV/HS protocol checks with deterministic Store and native KV seams."""

import hashlib
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import transformers.configuration_utils
from transformers import PretrainedConfig, Qwen3OmniMoeConfig
from vllm import SamplingParams
from vllm.config import CacheConfig, DeviceConfig, KVEventsConfig, KVTransferConfig, SchedulerConfig, VllmConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import MooncakeStoreConnector
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    BlobBlockHashes,
    ChunkedTokenDatabase,
    LoadSpec,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    ReqMeta,
    TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    KeyMetadata,
    LayerRangeObjects,
    RankLocalStoreLayout,
    StoreLayout,
    TPShardedStoreLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import MooncakeStoreConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import MooncakeStoreScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import MooncakeStoreService
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (
    KVCacheStoreSendingThread,
    LookupKeyClient,
    MooncakeStoreWorker,
)
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
from vllm.renderers.base import BaseRenderer
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import KVConnectorBlockState, NewRequestData, SchedulerOutput

# Upstream #61452 retired the spec classes and the flat KVCacheGroupSpec:
# ordinary full attention is the pin's AttentionSpec allocated by
# FullAttentionManager; a sliding-window group stands in for the retired
# CrossAttentionSpec in the rejection case (any other manager is rejected
# by the connector's startup guard).
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.distributed.kv_transfer.mooncake import connector as connector_module
from vllm_omni.distributed.kv_transfer.mooncake.config import MooncakeConfig, is_omni_mooncake_connector
from vllm_omni.distributed.kv_transfer.mooncake.connector import (
    Attempt,
    JointMetadata,
    JointStoreScheduler,
    JointStoreWorker,
    OmniMooncakeStoreConnector,
    PendingSave,
    cache_namespace,
)
from vllm_omni.distributed.kv_transfer.mooncake.thinker_captures import RequestHS, encode_hs, hs_key

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class MemoryStore:
    """Pinned Store's immutable duplicate-put behavior without native buffers."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail_put: set[str] = set()
        self.batch_reads: list[int] = []

    def get(self, key: str) -> bytes | None:
        return self.objects.get(key)

    def get_batch(self, keys: list[str]) -> list[bytes]:
        # The pinned binding returns empty bytes for each missing key.
        self.batch_reads.append(len(keys))
        return [self.objects.get(key, b"") for key in keys]

    def put(self, key: str, payload: bytes) -> int:
        if key in self.fail_put:
            return -1
        self.objects.setdefault(key, payload)
        return 0

    def is_exist(self, key: str) -> int:
        return int(key in self.objects)

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [self.is_exist(key) for key in keys]

    def remove(self, key: str, force: bool = False) -> int:
        return 0 if self.objects.pop(key, None) is not None else -1


def token_database(store_layout: StoreLayout | None = None) -> ChunkedTokenDatabase:
    # The pin requires an explicit layout and reads store_layout.hash_block_size;
    # it also carries KeyMetadata inside LayerRangeObjects rather than on the
    # layout itself. This rebuilds the rank-local default it retired.
    metadata = KeyMetadata("test", 0, 0, 0, (0, 0))
    if store_layout is None:
        store_layout = RankLocalStoreLayout(4, 4, LayerRangeObjects((metadata,), {}))
    return ChunkedTokenDatabase(metadata, 4, store_layout=store_layout)


def kv_key(block_hash: bytes) -> str:
    return token_database().store_layout.key_for(0, block_hash)


@dataclass
class WorkerSeam:
    store: MemoryStore
    token_dbs: list[ChunkedTokenDatabase] = field(default_factory=lambda: [token_database()])
    kv_connector_stats: MooncakeStoreConnectorStats = field(default_factory=MooncakeStoreConnectorStats)

    def _record_kv_connector_operation(self, operation, duration_seconds, num_keys, **fields):
        # The pinned stats class checks the adapter's argument names.
        self.kv_connector_stats.record_operation(operation, duration_seconds, num_keys, **fields)


def recorded(owner, operation):
    """One operation's telemetry records, without their wall-clock durations."""
    return [
        (record["num_keys"], record["num_bytes"], record["status"], record["num_failed_keys"])
        for record in owner.kv_connector_stats.data.get(operation, [])
    ]


@dataclass
class LookupClientSeam:
    discarded: list[str] = field(default_factory=list)

    def discard(self, req_id: str) -> None:
        self.discarded.append(req_id)


@dataclass
class SchedulerSeam:
    load_specs: dict[str, LoadSpec] = field(default_factory=dict)
    client: LookupClientSeam = field(default_factory=LookupClientSeam)
    reused_tokens: dict[str, int] = field(default_factory=dict)


@dataclass
class ClockSeam:
    """Stands in for the connector module's `time`; sleeping advances the clock."""

    now: float = 0.0

    def monotonic(self) -> float:
        return self.now

    def perf_counter(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class PlatformSeam:
    cuda: bool

    def is_cuda(self) -> bool:
        return self.cuda


@dataclass
class HFConfigSeam:
    model_type: str = "qwen3_omni_moe_thinker"


@dataclass
class ModelConfigSeam:
    model_stage: str = "thinker"
    hf_config: HFConfigSeam | PretrainedConfig = field(default_factory=HFConfigSeam)
    session_mode: str = "turn"
    engine_output_type: str = "latent"
    hf_text_config: object | None = None
    dtype: torch.dtype = torch.bfloat16
    quantization: str | None = None
    multimodal_config: MultiModalConfig = field(default_factory=MultiModalConfig)
    _qwen3_omni_handoff_config: Qwen3OmniMoeConfig | None = None


@dataclass
class ParallelConfigSeam:
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    decode_context_parallel_size: int = 1
    prefill_context_parallel_size: int = 1
    data_parallel_index: int = 0


@dataclass
class CacheConfigSeam:
    enable_prefix_caching: bool = False


@dataclass
class ServingConfigSeam:
    kv_transfer_config: KVTransferConfig
    model_config: ModelConfigSeam = field(default_factory=ModelConfigSeam)
    parallel_config: ParallelConfigSeam = field(default_factory=ParallelConfigSeam)
    cache_config: CacheConfigSeam = field(default_factory=CacheConfigSeam)
    speculative_config: object | None = None
    lora_config: object | None = None
    quant_config: object | None = None
    # Read by the pinned `BaseRenderer._process_mm_uuids`: an EC transfer
    # instance shares its encoder cache across replicas, so request-local media
    # names are only safe without one.
    ec_transfer_config: object | None = None


class ManualExecutor:
    """A submitted copy completes only when the test explicitly advances it."""

    def __init__(self):
        self.jobs = []

    def submit(self, function, *args):
        future: Future[object] = Future()
        self.jobs.append((future, function, args))
        return future

    def run(self, index=0):
        future, function, args = self.jobs[index]
        try:
            result = function(*args)
        except (ValueError, RuntimeError, OSError, TypeError) as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)
        return future


def captures(start, end):
    rows = torch.arange(start * 3, end * 3, dtype=torch.float32).reshape(end - start, 3)
    return {"embedding": rows, "hidden": rows + 100}


@pytest.fixture
def connector(monkeypatch):
    connector = OmniMooncakeStoreConnector.__new__(OmniMooncakeStoreConnector)
    connector._closed = True  # No real native resources to close in __del__.
    connector._role = KVConnectorRole.WORKER
    connector._lock = threading.RLock()
    connector._read_executor = ManualExecutor()
    connector._save_executor = ManualExecutor()
    connector._attempts = {}
    connector._reads = {}
    connector._saves = {}
    connector._reserved_bytes = 0
    connector._scheduler_attempts = {}
    connector._local_tokens = {}
    connector.local_prefix_caching = False
    connector._prefix_cache_promoter = None
    connector._lookup_started = {}
    connector._lookup_stats = MooncakeStoreConnectorStats()
    connector._lookup_probe = None
    connector._bypass = set()
    connector._retired = set()
    connector._cancelled = set()
    connector._delivered_until = {}
    connector.settings = MooncakeConfig(
        config_file="unused-in-unit-test.json",
        namespace="test-model-revision",
        model_revision="pinned-model-revision",
        max_hs_bytes=1024 * 1024,
        max_pending_transfers=4,
        load_timeout_seconds=30,
    )
    connector.namespace = "test-model-revision"
    connector.block_size = 4
    connector.hidden_layer = 24
    connector.hidden_size = 3
    connector.hs_dtype = torch.float32
    connector._row_bytes = 24
    connector.connector_worker = WorkerSeam(MemoryStore())
    connector.connector_scheduler = SchedulerSeam()
    connector.native_result = KVConnectorTransferResults()
    connector.native_retired = set()
    connector.native_loads = 0

    def poll(self, retired):
        self.native_retired.update(retired)
        result, self.native_result = self.native_result, KVConnectorTransferResults()
        return result

    def start(self, _context, **_kwargs):
        self.native_loads += 1

    monkeypatch.setattr(MooncakeStoreConnector, "get_transfer_results", poll)
    monkeypatch.setattr(MooncakeStoreConnector, "get_block_ids_with_load_errors", lambda _self: set())
    monkeypatch.setattr(MooncakeStoreConnector, "start_load_kv", start)
    monkeypatch.setattr(MooncakeStoreConnector, "update_connector_output", lambda *_: None)
    monkeypatch.setattr(
        MooncakeStoreConnector, "bind_connector_metadata", lambda self, meta: setattr(self, "meta", meta)
    )
    monkeypatch.setattr(MooncakeStoreConnector, "_get_connector_metadata", lambda self: self.meta)
    return connector


def install_attempt(connector, *, req_id="request", token="attempt", prompt_len=9):
    attempt = Attempt(req_id, token, prompt_len, [b"first", b"second", b"third"])
    connector._attempts[req_id] = attempt
    return attempt


def save_prefix(connector, attempt, blocks):
    store = connector.connector_worker.store
    for index, block_hash in enumerate(attempt.hashes[:blocks]):
        payload = encode_hs(connector._spec(block_hash, index), captures(index * 4, (index + 1) * 4))
        key = hs_key(connector.namespace, block_hash)
        store.objects[key] = payload
        store.objects[key + ":ready"] = hashlib.sha256(payload).digest()
        store.objects[kv_key(block_hash)] = b"kv"


def begin_read(connector, attempt, tokens=8, local_tokens=0):
    connector.meta = MooncakeStoreConnectorMetadata({attempt.token}, set())
    connector.meta.requests.append(
        ReqMeta(
            req_id=attempt.token,
            token_len_chunk=tokens,
            block_hashes=attempt.hashes,
            num_prompt_tokens=attempt.prompt_len,
            load_spec=LoadSpec(vllm_cached_tokens=local_tokens, kvpool_cached_tokens=tokens, can_load=True),
            block_ids=([11, 12, 13],),
        )
    )
    connector.start_load_kv(None)
    return connector._reads[attempt.token]


def joint_metadata(*, omni_retired, omni_cancelled, omni_finished, omni_attempts, requests):
    native = MooncakeStoreConnectorMetadata(set(omni_attempts), omni_retired - omni_finished)
    native.requests = requests
    return JointMetadata(native, omni_attempts, omni_finished, omni_cancelled)


def capture_meta(attempt):
    return ReqMeta(
        req_id=attempt.req_id,
        token_len_chunk=0,
        block_ids=([11, 12, 13],),
        block_hashes=attempt.hashes,
        num_prompt_tokens=attempt.prompt_len,
    )


def joint_worker(max_hs_tokens):
    worker = JointStoreWorker.__new__(JointStoreWorker)
    worker.hs_namespace, worker.block_size, worker.max_hs_tokens = "ns", 4, max_hs_tokens
    worker.store = MemoryStore()
    worker._kv_connector_stats_lock = threading.Lock()
    worker.kv_connector_stats = MooncakeStoreConnectorStats()
    return worker


def test_lookup_stops_at_missing_hs_pair_and_clamps_native_boundary(monkeypatch):
    worker = joint_worker(max_hs_tokens=20)
    hashes = [b"a", b"b", b"c"]
    for block_hash in hashes:
        worker.store.objects[hs_key("ns", block_hash)] = b"hs"
        worker.store.objects[hs_key("ns", block_hash) + ":ready"] = b"ready"
    del worker.store.objects[hs_key("ns", b"b") + ":ready"]
    monkeypatch.setattr(MooncakeStoreWorker, "lookup", lambda *_: MooncakeLookupResult(12, (TailKeyBoundary(0, 12),)))
    result = worker.lookup(12, hashes)
    assert result.hit_length == 4
    assert result.tail_key_boundaries == (TailKeyBoundary(0, 4),)


def test_lookup_caps_read_memory_at_complete_block(monkeypatch):
    worker = joint_worker(max_hs_tokens=7)
    for block_hash in (b"a", b"b"):
        worker.store.objects[hs_key("ns", block_hash)] = b"hs"
        worker.store.objects[hs_key("ns", block_hash) + ":ready"] = b"ready"
    monkeypatch.setattr(MooncakeStoreWorker, "lookup", lambda *_: MooncakeLookupResult(8, (TailKeyBoundary(0, 8),)))
    assert worker.lookup(8, [b"a", b"b"]).hit_length == 4


def test_failed_native_lookup_stays_a_failure(monkeypatch):
    worker = joint_worker(max_hs_tokens=20)
    worker.store.batch_is_exist = Mock()
    monkeypatch.setattr(MooncakeStoreWorker, "lookup", lambda *_: None)
    assert worker.lookup(12, [b"a", b"b", b"c"]) is None
    worker.store.batch_is_exist.assert_not_called()
    assert recorded(worker, "joint_lookup") == []


def test_lookup_rpc_hash_views_match_scheduler_byte_keys(monkeypatch):
    worker = joint_worker(max_hs_tokens=8)
    for block_hash in (b"aaaa", b"bbbb"):
        worker.store.objects[hs_key("ns", block_hash)] = b"hs"
        worker.store.objects[hs_key("ns", block_hash) + ":ready"] = b"ready"
    monkeypatch.setattr(MooncakeStoreWorker, "lookup", lambda *_: MooncakeLookupResult(8, (TailKeyBoundary(0, 8),)))
    hashes = BlobBlockHashes(memoryview(b"aaaabbbb"), 4)
    assert worker.lookup(8, hashes).hit_length == 8


def test_kv_completion_waits_for_hs_before_readmission(connector):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    pending = begin_read(connector, attempt)
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    result = connector.get_transfer_results(set())
    assert result.finished_recving == set()
    assert attempt.rows is None
    assert pending.kv_done
    connector._read_executor.run()
    result = connector.get_transfer_results(set())
    assert result.finished_recving == {attempt.req_id}
    assert result.failed_recving == set()
    assert attempt.rows is not None
    assert connector._reserved_bytes == 0


@pytest.mark.parametrize("damage", ["missing", "truncated", "wrong_commit", "failed_batch"])
def test_invalid_hs_reports_failure_and_waits_for_native_copy(connector, damage):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    key = hs_key(connector.namespace, attempt.hashes[0])
    store = connector.connector_worker.store
    if damage == "missing":
        del store.objects[key]
    elif damage == "truncated":
        store.objects[key] = store.objects[key][:-1]
        store.objects[key + ":ready"] = hashlib.sha256(store.objects[key]).digest()
    elif damage == "wrong_commit":
        store.objects[key + ":ready"] = b"other-writer"
    else:
        # The pinned binding's result when its client is unavailable.
        store.get_batch = lambda keys: [b""]
    begin_read(connector, attempt)
    connector._read_executor.run()
    first = connector.get_transfer_results(set())
    assert first.failed_recving == {attempt.req_id}
    assert first.finished_recving == set()
    assert attempt.rows is None
    assert connector._reads
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    second = connector.get_transfer_results(set())
    assert second.finished_recving == {attempt.req_id}
    assert second.failed_recving == set()
    assert connector._reserved_bytes == 0
    assert not connector._reads


def test_hs_load_past_the_prompt_recomputes_instead_of_raising(connector):
    # Valid stored rows that extend past the prompt cannot be restored; the
    # load fails and the request recomputes, as for any invalid HS.
    attempt = install_attempt(connector, prompt_len=8)
    save_prefix(connector, attempt, 3)
    begin_read(connector, attempt, tokens=12)
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    connector._read_executor.run()
    result = connector.get_transfer_results(set())
    assert result.failed_recving == {attempt.req_id}
    assert result.finished_recving == {attempt.req_id}
    assert attempt.rows is None
    assert connector._reserved_bytes == 0
    assert not connector._reads


def test_timeout_drains_gpu_before_retry_and_keeps_live_cpu_reservation(connector):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    pending = begin_read(connector, attempt)
    pending.deadline = time.monotonic() - 1
    first = connector.get_transfer_results(set())
    assert first.failed_recving == {attempt.req_id}
    assert first.finished_recving == set()
    assert connector._reserved_bytes == pending.reserved_bytes
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    second = connector.get_transfer_results(set())
    assert second.finished_recving == {attempt.req_id}
    assert connector._reserved_bytes == pending.reserved_bytes
    assert attempt.rows is None
    connector._read_executor.run()
    third = connector.get_transfer_results(set())
    assert third.finished_recving == set()
    assert connector._reserved_bytes == 0
    assert not connector._reads


def test_failed_load_bypasses_lookup_for_affected_request_only(connector, monkeypatch):
    calls = []

    def lookup(_self, request, _count):
        calls.append(request.request_id)
        return 8, True

    monkeypatch.setattr(
        MooncakeStoreConnector,
        "get_num_new_matched_tokens",
        lookup,
    )
    connector._scheduler_attempts["bad"] = "first-attempt"
    connector.connector_scheduler.load_specs["bad"] = LoadSpec(0, 8, True)
    connector.update_connector_output(KVConnectorOutput(failed_recving={"bad"}))
    assert connector.get_num_new_matched_tokens(
        Request("bad", [1, 2], SamplingParams(max_tokens=1), pooling_params=None), 0
    ) == (0, False)
    assert "bad" not in connector.connector_scheduler.load_specs
    assert connector.get_num_new_matched_tokens(
        Request("other", [1, 2], SamplingParams(max_tokens=1), pooling_params=None), 0
    ) == (8, True)
    assert calls == ["other"]


def test_scheduler_metadata_retains_native_contract_and_attempt_ownership(connector, monkeypatch):
    native = MooncakeStoreConnectorMetadata({"active"}, {"preempted"})
    monkeypatch.setattr(MooncakeStoreConnector, "build_connector_meta", lambda *_: native)
    connector._scheduler_attempts = {"finished": "old-finished", "preempted": "old-preempted"}
    connector._bypass = {"finished", "preempted"}
    connector._cancelled = {"finished"}
    step = SchedulerOutput.make_empty()
    step.finished_req_ids = {"finished"}
    step.preempted_req_ids = {"preempted"}
    step.num_scheduled_tokens = {"active": 1}

    metadata = connector.build_connector_meta(step)

    assert isinstance(metadata, JointMetadata)
    assert isinstance(metadata, MooncakeStoreConnectorMetadata)
    assert metadata.requests is native.requests
    assert metadata.unfinished_request_ids == {"active"}
    assert set(metadata.omni_attempts) == {"active"}
    assert metadata.preempted_req_ids == {"preempted"}
    assert metadata.omni_finished == {"finished"}
    assert metadata.omni_cancelled == {"finished", "preempted"}
    assert not connector._bypass
    assert not connector._cancelled


def test_cancellation_and_request_id_reuse_reject_old_completion(connector):
    old = install_attempt(connector, token="old")
    save_prefix(connector, old, 2)
    begin_read(connector, old)
    connector.bind_connector_metadata(
        joint_metadata(
            omni_retired={old.req_id},
            omni_cancelled={old.req_id},
            omni_finished={old.req_id},
            omni_attempts={old.req_id: "new"},
            requests=[],
        )
    )
    assert old.cancelled
    assert connector.current_attempt(old.req_id) == "new"
    assert connector.capture_step(old.req_id, "old", 0, 9, captures(0, 4)) is None
    connector._read_executor.run()
    connector.native_result = KVConnectorTransferResults(finished_recving={"old"})
    result = connector.get_transfer_results(set())
    assert result.finished_recving == set()
    assert result.failed_recving == set()
    assert "old" in connector.native_retired
    assert connector._attempts[old.req_id].rows is None
    assert connector._reserved_bytes == 0


def test_capture_first_partial_and_full_hit_have_each_prompt_row_once(connector):
    cold = install_attempt(connector, req_id="cold", token="cold", prompt_len=9)
    output = connector.capture_step("cold", "cold", 0, 9, captures(0, 5))
    assert torch.equal(output["embedding"], captures(0, 5)["embedding"])
    output = connector.capture_step("cold", "cold", 5, 9, captures(5, 10))
    assert torch.equal(output["hidden"], captures(5, 10)["hidden"])
    partial = install_attempt(connector, req_id="partial", token="partial", prompt_len=9)
    partial.rows = RequestHS(9, 4, 4096)
    partial.rows.restore(captures(0, 4))
    output = connector.capture_step("partial", "partial", 4, 9, captures(4, 10))
    assert torch.equal(output["embedding"], captures(0, 10)["embedding"])
    full = install_attempt(connector, req_id="full", token="full", prompt_len=8)
    full.rows = RequestHS(8, 4, 4096)
    full.rows.restore(captures(0, 8))
    output = connector.capture_step("full", "full", 7, 8, captures(7, 9))
    assert torch.equal(output["hidden"], captures(0, 9)["hidden"])
    output = connector.capture_step("full", "full", 9, 8, captures(9, 10))
    assert torch.equal(output["embedding"], captures(9, 10)["embedding"])
    assert cold.rows is not None


def test_full_save_queue_preserves_output_and_stops_later_saves(connector):
    attempt = install_attempt(connector)
    connector.settings = replace(connector.settings, max_pending_transfers=1)
    queued: Future[None] = Future()
    connector._saves[queued] = PendingSave(attempt, [], 0)
    output = connector.capture_step(attempt.req_id, attempt.token, 0, 9, captures(0, 4))
    assert torch.equal(output["embedding"], captures(0, 4)["embedding"])
    assert not connector._save_executor.jobs
    assert attempt.rows.buffered_bytes == 0
    # Lookups stop at the dropped block, so later blocks are not saved even
    # once the queue has room again.
    del connector._saves[queued]
    output = connector.capture_step(attempt.req_id, attempt.token, 4, 9, captures(4, 8))
    assert torch.equal(output["embedding"], captures(4, 8)["embedding"])
    assert not connector._save_executor.jobs


def test_admission_gap_preserves_previously_queued_prefix(connector):
    attempt = install_attempt(connector)
    connector.settings = replace(connector.settings, max_pending_transfers=1)
    store = connector.connector_worker.store
    store.objects[kv_key(attempt.hashes[0])] = b"kv"
    connector.capture_step(attempt.req_id, attempt.token, 0, 9, captures(0, 4))
    connector.capture_step(attempt.req_id, attempt.token, 4, 9, captures(4, 8))
    assert not attempt.rows.save_enabled
    connector._save_executor.run().result()
    assert hs_key(connector.namespace, attempt.hashes[0]) + ":ready" in store.objects
    assert hs_key(connector.namespace, attempt.hashes[1]) not in store.objects


class LateKVStore(MemoryStore):
    """The first block's KV object appears only at the second existence poll."""

    def __init__(self, late_kv_key: str) -> None:
        super().__init__()
        self.late_kv_key = late_kv_key
        self.polls = 0
        self.records: list[str] = []
        self.records_before_late_kv: int | None = None

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        self.polls += 1
        if self.polls == 2:
            self.records_before_late_kv = len(self.records)
            self.objects[self.late_kv_key] = b"kv"
        return super().batch_is_exist(keys)

    def put(self, key: str, payload: bytes) -> int:
        if key.endswith(":ready"):
            self.records.append(key)
        return super().put(key, payload)


def test_save_publishes_completion_records_in_block_order(connector):
    attempt = install_attempt(connector)
    first_kv, second_kv = (kv_key(block_hash) for block_hash in attempt.hashes[:2])
    store = LateKVStore(first_kv)
    store.objects[second_kv] = b"kv"
    connector.connector_worker = WorkerSeam(store)
    connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4)), (4, 8, captures(4, 8))], 0))
    # The second block's KV existed first, but its record waited for the first.
    assert store.records_before_late_kv == 0
    assert store.records == [hs_key(connector.namespace, block_hash) + ":ready" for block_hash in attempt.hashes[:2]]


@pytest.mark.parametrize("shards", [1, 2], ids=["rank-local", "multiple-store-shards"])
def test_hs_ready_waits_for_all_native_store_layout_shards(connector, shards):
    attempt = install_attempt(connector)
    db = token_database()
    if shards > 1:
        db.store_layout = TPShardedStoreLayout(db.metadata, 4, 4, local_tp_size=1, store_tp_size=shards, tp_rank=0)
    keys = [db.store_layout.key_for(shard, attempt.hashes[0]) for shard in db.store_layout.local_shard_ids]
    store = LateKVStore(keys[-1])
    for key in keys[:-1]:
        store.objects[key] = b"kv"
    connector.connector_worker = WorkerSeam(store, token_dbs=[db])
    assert connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4))], 0))
    assert store.records_before_late_kv == 0
    assert store.records == [hs_key(connector.namespace, attempt.hashes[0]) + ":ready"]


def test_hs_save_without_native_kv_shards_publishes_nothing(connector):
    attempt = install_attempt(connector)
    db = token_database()
    db.store_layout = SimpleNamespace(local_shard_ids=(), key_for=db.store_layout.key_for)
    store = connector.connector_worker.store
    connector.connector_worker = WorkerSeam(store, token_dbs=[db])
    assert not connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4))], 0))
    key = hs_key(connector.namespace, attempt.hashes[0])
    assert key not in store.objects
    assert key + ":ready" not in store.objects


@pytest.mark.parametrize(
    ("name", "module", "expected"),
    [
        ("OmniMooncakeStoreConnector", "vllm_omni.distributed.kv_transfer.mooncake.connector", True),
        ("OmniMooncakeStoreConnector", None, False),
        ("OmniMooncakeStoreConnector", "custom.connector", False),
        ("MooncakeStoreConnector", "vllm_omni.distributed.kv_transfer.mooncake.connector", False),
    ],
)
def test_connector_identity_requires_its_name_and_module(name, module, expected):
    config = KVTransferConfig(kv_connector=name, kv_connector_module_path=module, kv_role="kv_both")
    assert is_omni_mooncake_connector(config) is expected
    assert not is_omni_mooncake_connector(None)


def test_hs_admission_failure_still_waits_for_native_gpu_copy(connector):
    attempt = install_attempt(connector)
    connector.settings = replace(connector.settings, max_hs_bytes=1)
    pending = begin_read(connector, attempt)
    assert pending.future is None
    assert connector.native_loads == 1
    first = connector.get_transfer_results(set())
    assert first.failed_recving == {attempt.req_id}
    assert first.finished_recving == set()
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    second = connector.get_transfer_results(set())
    assert second.finished_recving == {attempt.req_id}
    assert attempt.rows is None


def test_save_publishes_commit_after_kv_and_hs_exist(connector):
    attempt = install_attempt(connector)
    block_hash = attempt.hashes[0]
    store = connector.connector_worker.store
    store.objects[kv_key(block_hash)] = b"kv"
    connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4))], 0))
    key = hs_key(connector.namespace, block_hash)
    assert store.objects[key + ":ready"] == hashlib.sha256(store.objects[key]).digest()


@pytest.mark.parametrize("kv_ready", [False, True])
def test_slow_hs_write_preserves_kv_readiness_budget(connector, monkeypatch, kv_ready):
    attempt = install_attempt(connector)
    connector.settings = replace(connector.settings, load_timeout_seconds=1)
    store = connector.connector_worker.store
    key = hs_key(connector.namespace, attempt.hashes[0])
    if kv_ready:
        store.objects[kv_key(attempt.hashes[0])] = b"kv"
    clock = ClockSeam()
    put = store.put

    def slow_put(name, payload):
        if name == key:
            clock.now += 2
        return put(name, payload)

    monkeypatch.setattr(store, "put", slow_put)
    monkeypatch.setattr(connector_module, "time", clock)
    monkeypatch.setattr(connector_module, "_KV_POLL_SECONDS", 1)
    saved = connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4))], 0))

    assert saved is kv_ready
    assert (key + ":ready" in store.objects) is kv_ready
    assert clock.now == (2 if kv_ready else 3)


def test_failed_save_cannot_publish_completion(connector):
    attempt = install_attempt(connector)
    key = hs_key(connector.namespace, attempt.hashes[0])
    store = connector.connector_worker.store
    store.fail_put.add(key)
    connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4))], 0))
    assert key not in store.objects
    assert key + ":ready" not in store.objects


@pytest.mark.parametrize("failure", ["put", "readback", "timeout", "ready", "remove", "exception"])
def test_save_failure_stops_already_queued_and_future_saves(connector, monkeypatch, failure):
    attempt = install_attempt(connector, prompt_len=13)
    store = connector.connector_worker.store
    first, second = (hs_key(connector.namespace, block_hash) for block_hash in attempt.hashes[:2])
    for block_hash in attempt.hashes:
        store.objects[kv_key(block_hash)] = b"kv"
    if failure in ("put", "ready"):
        store.fail_put.add(first if failure == "put" else first + ":ready")
    elif failure == "remove":
        store.objects[first + ":ready"] = b"stale"
        monkeypatch.setattr(store, "remove", lambda *_args, **_kwargs: -1)
    elif failure == "timeout":
        del store.objects[kv_key(attempt.hashes[0])]
        connector.settings = replace(connector.settings, load_timeout_seconds=0.01)
    else:
        original_get = store.get

        def failed_read(key):
            if key == first:
                if failure == "exception":
                    raise OSError("HS read-back failed")
                return b""
            return original_get(key)

        monkeypatch.setattr(store, "get", failed_read)
    for start in (0, 4):
        output = connector.capture_step(attempt.req_id, attempt.token, start, 13, captures(start, start + 4))
        assert torch.equal(output["embedding"], captures(start, start + 4)["embedding"])
    futures = list(connector._saves)
    connector._save_executor.run(0)
    assert futures[1].result() is False
    assert not attempt.rows.save_enabled
    assert second not in store.objects
    assert second + ":ready" not in store.objects
    assert store.objects.get(first + ":ready") == (b"stale" if failure == "remove" else None)
    output = connector.capture_step(attempt.req_id, attempt.token, 8, 13, captures(8, 12))
    assert torch.equal(output["hidden"], captures(8, 12)["hidden"])
    assert len(connector._save_executor.jobs) == 1
    connector.get_transfer_results(set())
    assert connector._reserved_bytes == 0


def test_save_failure_preserves_successful_leading_blocks(connector):
    attempt = install_attempt(connector, prompt_len=13)
    store = connector.connector_worker.store
    keys = [hs_key(connector.namespace, block_hash) for block_hash in attempt.hashes]
    for block_hash in attempt.hashes:
        store.objects[kv_key(block_hash)] = b"kv"
    store.fail_put.add(keys[1])
    connector.capture_step(attempt.req_id, attempt.token, 0, 13, captures(0, 8))
    connector.capture_step(attempt.req_id, attempt.token, 8, 13, captures(8, 12))
    futures = list(connector._saves)
    connector._save_executor.run(0).result()
    assert futures[1].result() is False
    assert keys[0] + ":ready" in store.objects
    assert keys[1] not in store.objects
    assert keys[2] not in store.objects
    assert connector._reserved_bytes == 0


@pytest.mark.parametrize("fail_predecessor", [False, True])
def test_queued_successor_leaves_a_save_worker_for_other_requests(connector, monkeypatch, fail_predecessor):
    attempt = install_attempt(connector)
    other = install_attempt(connector, req_id="other", token="other")
    other.hashes = [b"other"]
    store = connector.connector_worker.store
    first, second = (hs_key(connector.namespace, block_hash) for block_hash in attempt.hashes[:2])
    first_kv = kv_key(attempt.hashes[0])
    for block_hash in [*attempt.hashes[:2], *other.hashes]:
        store.objects[kv_key(block_hash)] = b"kv"
    if fail_predecessor:
        store.fail_put.add(first + ":ready")
    first_waiting, release = threading.Event(), threading.Event()
    poll = store.batch_is_exist

    def blocked_poll(keys):
        if first_kv in keys:
            first_waiting.set()
            assert release.wait(timeout=5)
        return poll(keys)

    monkeypatch.setattr(store, "batch_is_exist", blocked_poll)
    with ThreadPoolExecutor(max_workers=2) as executor:
        connector._save_executor = executor
        try:
            connector.capture_step(attempt.req_id, attempt.token, 0, 9, captures(0, 4))
            assert first_waiting.wait(timeout=5)
            connector.capture_step(attempt.req_id, attempt.token, 4, 9, captures(4, 8))
            connector.capture_step(other.req_id, other.token, 0, 9, captures(0, 4))
            futures = list(connector._saves)
            assert futures[2].result(timeout=2), "another request's save waited behind a queued successor"
            assert second not in store.objects
            assert not futures[1].done()
        finally:
            release.set()
        if fail_predecessor:
            with pytest.raises(RuntimeError, match="completion record write failed"):
                futures[0].result(timeout=5)
        else:
            assert futures[0].result(timeout=5)
        assert futures[1].result(timeout=5) is not fail_predecessor
    assert (second + ":ready" in store.objects) is not fail_predecessor
    assert attempt.rows.save_enabled is not fail_predecessor
    assert connector._reserved_bytes == 0


def test_shutdown_drains_deferred_saves(connector, monkeypatch):
    attempt = install_attempt(connector)
    store = KVPollStore([kv_key(attempt.hashes[0])])
    connector.connector_worker = WorkerSeam(store)
    connector._read_executor = None
    connector._save_executor = ThreadPoolExecutor(max_workers=2)
    connector._closed = False
    monkeypatch.setattr(MooncakeStoreConnector, "shutdown", lambda _self: None)
    try:
        connector.capture_step(attempt.req_id, attempt.token, 0, 9, captures(0, 4))
        assert store.saves_waiting.wait(timeout=5)
        connector.capture_step(attempt.req_id, attempt.token, 4, 9, captures(4, 8))
        futures = list(connector._saves)
    finally:
        connector.shutdown()
    assert [future.result(timeout=5) for future in futures] == [False, False]
    assert connector._reserved_bytes == 0
    assert not connector._saves
    assert hs_key(connector.namespace, attempt.hashes[1]) not in store.objects


@pytest.mark.parametrize("cancelled", [False, True])
def test_large_deferred_save_queue_releases_every_successor(connector, cancelled):
    blocks = 513
    attempt = install_attempt(connector, prompt_len=blocks * 4 + 1)
    attempt.hashes = [f"block-{index}".encode() for index in range(blocks)]
    connector.settings = replace(connector.settings, max_pending_transfers=1024, max_hs_bytes=64 * 1024 * 1024)
    store = connector.connector_worker.store
    store.fail_put.add(hs_key(connector.namespace, attempt.hashes[0]))
    for start in range(0, blocks * 4, 4):
        connector.capture_step(attempt.req_id, attempt.token, start, attempt.prompt_len, captures(start, start + 4))
    futures = list(connector._saves)
    assert len(connector._save_executor.jobs) == 1

    other = install_attempt(connector, req_id="other", token="other")
    other.hashes = [b"other"]
    store.objects[kv_key(other.hashes[0])] = b"kv"
    connector.capture_step(other.req_id, other.token, 0, 9, captures(0, 4))
    other_future = next(reversed(connector._saves))
    if cancelled:
        attempt.cancelled = True
        connector._save_executor.jobs[0][0].cancel()
    else:
        assert connector._save_executor.run(0).result() is False
    assert all(future.done() for future in futures)
    assert all(future.result() is False for future in futures)
    assert not other_future.done()
    assert connector._reserved_bytes == connector._saves[other_future].reserved_bytes
    assert connector._save_executor.run(1).result() is True
    assert other_future.result() is True
    assert connector._reserved_bytes == 0


def test_duplicate_save_publishes_actual_immutable_winner(connector):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 1)
    key = hs_key(connector.namespace, attempt.hashes[0])
    original = connector.connector_worker.store.objects[key]
    different = {name: tensor + 3 for name, tensor in captures(0, 4).items()}
    connector._save_hs(PendingSave(attempt, [(0, 4, different)], 0))
    assert connector.connector_worker.store.objects[key] == original
    assert connector.connector_worker.store.objects[key + ":ready"] == hashlib.sha256(original).digest()


def test_preemption_rejects_pending_handoff_and_preserves_delivered_watermark(connector):
    old = install_attempt(connector)
    published = connector.capture_step(old.req_id, old.token, 0, 9, captures(0, 5))
    assert published["embedding"].shape[0] == 5
    connector.bind_connector_metadata(
        joint_metadata(
            omni_retired={old.req_id},
            omni_cancelled={old.req_id},
            omni_finished=set(),
            omni_attempts={old.req_id: "resumed"},
            requests=[capture_meta(old)],
        )
    )
    # This old step was copied to CPU but not published when preemption arrived.
    assert connector.capture_step(old.req_id, old.token, 5, 9, captures(5, 8)) is None
    replay = connector.capture_step(old.req_id, "resumed", 0, 9, captures(0, 4))
    assert replay["embedding"].shape[0] == 0
    new = connector.capture_step(old.req_id, "resumed", 4, 9, captures(4, 9))
    assert torch.equal(new["embedding"], captures(5, 9)["embedding"])


def test_terminal_request_id_reuse_clears_delivered_watermark(connector):
    old = install_attempt(connector)
    connector.capture_step(old.req_id, old.token, 0, 9, captures(0, 4))
    connector.bind_connector_metadata(
        joint_metadata(
            omni_retired={old.req_id},
            omni_cancelled={old.req_id},
            omni_finished={old.req_id},
            omni_attempts={old.req_id: "new"},
            requests=[capture_meta(old)],
        )
    )
    new = connector.capture_step(old.req_id, "new", 0, 9, captures(0, 4))
    assert torch.equal(new["embedding"], captures(0, 4)["embedding"])


def test_native_block_failure_invalidates_joint_attempt(connector, monkeypatch):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    begin_read(connector, attempt)
    connector._read_executor.run()
    monkeypatch.setattr(MooncakeStoreConnector, "get_block_ids_with_load_errors", lambda _self: {11})
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    result = connector.get_transfer_results(set())
    assert result.finished_recving == {attempt.req_id}
    assert result.failed_recving == {attempt.req_id}
    assert attempt.rows is None
    assert connector.get_block_ids_with_load_errors() == set()


def test_write_without_kv_never_publishes_commit(connector, monkeypatch):
    attempt = install_attempt(connector)
    ticks = iter([0.0, 31.0])
    monkeypatch.setattr("vllm_omni.distributed.kv_transfer.mooncake.connector.time.monotonic", lambda: next(ticks))
    connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4))], 0))
    key = hs_key(connector.namespace, attempt.hashes[0])
    assert key in connector.connector_worker.store.objects
    assert key + ":ready" not in connector.connector_worker.store.objects


def test_normal_finish_allows_already_queued_save_to_drain(connector):
    attempt = install_attempt(connector)
    connector.connector_worker.store.objects[kv_key(attempt.hashes[0])] = b"kv"
    connector.capture_step(attempt.req_id, attempt.token, 0, 9, captures(0, 4))
    connector.bind_connector_metadata(
        joint_metadata(
            omni_retired={attempt.req_id},
            omni_cancelled=set(),
            omni_finished={attempt.req_id},
            omni_attempts={},
            requests=[],
        )
    )
    assert not attempt.cancelled
    assert connector.capture_step(attempt.req_id, attempt.token, 4, 9, captures(4, 8)) is None
    connector._save_executor.run()
    connector.get_transfer_results(set())
    key = hs_key(connector.namespace, attempt.hashes[0])
    assert key + ":ready" in connector.connector_worker.store.objects
    assert connector._reserved_bytes == 0


@pytest.mark.parametrize("reason", ["finished", "aborted", "preempted", "retry"])
def test_native_save_job_retirement_preserves_only_normal_finish(connector, reason):
    """Exercise upstream's ledger, which distinguishes finish from preemption."""
    attempt = install_attempt(connector)
    send = KVCacheStoreSendingThread.__new__(KVCacheStoreSendingThread)
    send.done_task_lock = threading.Lock()
    send.stored_requests = {attempt.token: {17}}
    send._completed_saves = {}
    send._saved_offset = {attempt.token: 4}
    send._skip_store_requests = set()
    send._retry_token_ids = {}
    worker = MooncakeStoreWorker.__new__(MooncakeStoreWorker)
    worker.kv_send_thread = send
    worker.finished_store_req = set()
    job = replace(capture_meta(attempt), req_id=attempt.token, store_job_id=17)
    connector.bind_connector_metadata(
        joint_metadata(
            omni_retired=set() if reason == "retry" else {attempt.req_id},
            omni_cancelled={attempt.req_id} if reason in ("aborted", "preempted") else set(),
            omni_finished={attempt.req_id} if reason in ("finished", "aborted") else set(),
            omni_attempts={attempt.req_id: "retry"} if reason == "retry" else {},
            requests=[],
        )
    )
    connector.get_transfer_results(set())
    # The pin moved preempted-ledger invalidation out of
    # _close_ended_store_requests into wait_for_save; run both halves of the
    # worker's per-step sequence the connector relies on.
    for req_id in connector.meta.preempted_req_ids:
        send.delete_finished_stored_request(req_id)
    worker._close_ended_store_requests(connector.native_retired, connector.meta)
    assert send.is_live_store_job(job) == (reason == "finished")
    if reason == "finished":
        assert send._saved_offset[attempt.token] == 4
        assert worker.finished_store_req == {attempt.token}
    send.finish_store_job(job)
    worker._close_ended_store_requests(set(), MooncakeStoreConnectorMetadata(set(), set()))
    assert attempt.token not in send.stored_requests
    assert attempt.token not in send._saved_offset
    assert send.take_completed_saves() == {17: 1}


def _full_attention_group(layer: str, spec: AttentionSpec) -> KVCacheGroup:
    """A pin-shaped group the mooncake connector's startup guard accepts.

    Upstream #61452 carries the allocation policy on the group: an ordinary
    full-attention layer is the pin's ``AttentionSpec`` allocated by
    ``FullAttentionManager``. The group takes the layer config's inner
    ``ManagerConfig`` (with ``manager_cls``/``params``), not the
    ``KVCacheLayerConfig`` wrapper itself.
    """
    layer_config = FullAttentionManager.layer_config(spec)
    return KVCacheGroup(
        dict.fromkeys([layer], layer_config.spec),
        layer_config.manager_config,
        layer_config.spec.block_size,
        layer_config.spec.dcp_sharded,
    )


def _source_tokens(connector, req_id: str) -> dict[str, int]:
    attempt = connector._attempts[req_id]
    return {
        "local_tokens": attempt.local_tokens,
        "external_tokens": attempt.external_tokens,
        "recomputed_tokens": attempt.recomputed_tokens,
    }


@pytest.fixture
def supported_config(monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.distributed.kv_transfer.mooncake.connector.current_platform", PlatformSeam(cuda=True)
    )
    config = ServingConfigSeam(
        kv_transfer_config=KVTransferConfig(
            kv_connector="OmniMooncakeStoreConnector", kv_load_failure_policy="recompute", kv_role="kv_both"
        )
    )
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=3, dtype=torch.float32)
    return config, KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[_full_attention_group("layer", spec)],
        kv_cache_layout="LBHNC",
    )


def test_supported_turn_configuration_passes_startup_guard(supported_config):
    OmniMooncakeStoreConnector._validate_supported(*supported_config)


@pytest.mark.parametrize("configured,resolved", [(True, False), (False, True)])
def test_quantization_rejected_for_an_otherwise_identical_checkpoint(supported_config, configured, resolved):
    from vllm.config.quantization import resolve_quantization_config
    from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig

    config, kv_config = supported_config
    config.model_config.hf_config = Qwen3OmniMoeConfig()
    OmniMooncakeStoreConnector._validate_supported(config, kv_config)
    if configured:
        config.model_config.quantization = "fp8_per_tensor"
    if resolved:
        args = resolve_quantization_config("fp8_per_tensor", None)
        assert args is not None
        config.quant_config = OnlineQuantizationConfig(args)
    # The checkpoint config, activation dtype and KV layout remain unchanged;
    # only runtime quantization differs from the accepted unquantized setup.
    with pytest.raises(ValueError, match="quantized Thinker"):
        OmniMooncakeStoreConnector._validate_supported(config, kv_config)


def test_duplex_sessions_pass_startup_guard(supported_config):
    # Qwen3-Omni duplex commits each utterance as an ordinary Thinker request.
    config, kv_config = supported_config
    config.model_config.session_mode = "duplex"
    OmniMooncakeStoreConnector._validate_supported(config, kv_config)


def test_duplex_sessions_reject_local_prefix_caching(supported_config):
    config, kv_config = supported_config
    config.model_config.session_mode = "duplex"
    config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="turn sessions only"):
        OmniMooncakeStoreConnector._validate_supported(config, kv_config)


@pytest.mark.parametrize(
    ("owner", "field", "value", "message"),
    [
        ("parallel_config", "tensor_parallel_size", 2, "single TP=1"),
        ("parallel_config", "pipeline_parallel_size", 2, "single TP=1"),
        ("parallel_config", "data_parallel_size", 2, "single TP=1"),
        ("parallel_config", "decode_context_parallel_size", 2, "single TP=1"),
        ("parallel_config", "prefill_context_parallel_size", 2, "single TP=1"),
        ("model_config", "model_stage", "talker", "Thinker only"),
        ("model_config", "hf_config", HFConfigSeam(model_type="qwen2_5_omni_thinker"), "Thinker only"),
        ("model_config", "multimodal_config", MultiModalConfig(mm_processor_cache_gb=0), "content-hashed"),
        ("model_config", "engine_output_type", "text", "capture outputs"),
        (None, "speculative_config", object(), "speculation"),
        (None, "lora_config", object(), "LoRA"),
        ("kv_transfer_config", "kv_load_failure_policy", "fail", "recompute"),
        ("kv_transfer_config", "kv_role", "kv_producer", "kv_both"),
    ],
)
def test_unsupported_serving_configuration_fails_at_startup(supported_config, owner, field, value, message):
    config, kv_config = supported_config
    target = config if owner is None else getattr(config, owner)
    setattr(target, field, value)
    with pytest.raises(ValueError, match=message):
        OmniMooncakeStoreConnector._validate_supported(config, kv_config)


def test_non_cuda_platform_fails_at_startup(supported_config, monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.distributed.kv_transfer.mooncake.connector.current_platform", PlatformSeam(cuda=False)
    )
    with pytest.raises(ValueError, match="CUDA"):
        OmniMooncakeStoreConnector._validate_supported(*supported_config)


@pytest.mark.parametrize(
    "groups",
    [
        [],
        [
            KVCacheGroup.from_layers(
                {
                    "layer": SlidingWindowManager.layer_config(
                        AttentionSpec(block_size=4, num_kv_heads=1, head_size=3, dtype=torch.float32),
                        sliding_window=8,
                    )
                }
            )
        ],
    ],
)
def test_unsupported_kv_layout_fails_at_startup(supported_config, groups):
    config, _ = supported_config
    with pytest.raises(ValueError, match="full.attention"):
        OmniMooncakeStoreConnector._validate_supported(
            config, KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=groups)
        )


def test_queued_saves_do_not_take_read_admission_slots(connector):
    connector.settings = replace(connector.settings, max_pending_transfers=1)
    writer = install_attempt(connector, req_id="writer", token="writer")
    connector._saves[Future()] = PendingSave(writer, [], 0)
    reader = install_attempt(connector, req_id="reader", token="reader")
    save_prefix(connector, reader, 2)
    pending = begin_read(connector, reader)
    assert not pending.failed
    assert pending.future is not None


class KVPollStore(MemoryStore):
    """Signals once a save has polled every expected, never-written KV key."""

    def __init__(self, kv_keys: list[str]) -> None:
        super().__init__()
        self.kv_keys = set(kv_keys)
        self.polled: set[str] = set()
        self.saves_waiting = threading.Event()

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        self.polled.update(self.kv_keys.intersection(keys))
        if self.polled == self.kv_keys:
            self.saves_waiting.set()
        return super().batch_is_exist(keys)


def test_saves_waiting_for_kv_do_not_delay_a_complete_read(connector):
    writers = [
        Attempt(f"writer-{index}", f"writer-{index}", 9, [f"w{index}-{block}".encode() for block in range(3)])
        for index in range(2)
    ]
    store = KVPollStore([kv_key(writer.hashes[0]) for writer in writers])
    connector.connector_worker = WorkerSeam(store)
    reader = install_attempt(connector, req_id="reader", token="reader")
    save_prefix(connector, reader, 2)
    connector._read_executor = ThreadPoolExecutor(max_workers=2)
    connector._save_executor = ThreadPoolExecutor(max_workers=2)
    try:
        for writer in writers:
            connector._attempts[writer.req_id] = writer
            connector.capture_step(writer.req_id, writer.token, 0, 9, captures(0, 4))
        # Both save workers are now polling for KV objects that never appear.
        assert store.saves_waiting.wait(timeout=5)
        assert connector._reserved_bytes == 0
        begin_read(connector, reader)
        connector.native_result = KVConnectorTransferResults(finished_recving={reader.token})
        deadline = time.monotonic() + 5
        finished: set[str] = set()
        while not finished:
            assert time.monotonic() < deadline, "a complete read waited behind saves"
            result = connector.get_transfer_results(set())
            assert not result.failed_recving
            finished = result.finished_recving
            time.sleep(0.001)
        assert finished == {reader.req_id}
        assert reader.rows is not None
        assert connector._saves and not any(future.done() for future in connector._saves)
        assert connector._reserved_bytes == 0
    finally:
        for writer in writers:
            writer.cancelled = True
        connector._read_executor.shutdown(wait=True)
        connector._save_executor.shutdown(wait=True)


@pytest.mark.parametrize("successor", [None, "retry"])
def test_cancelled_load_frees_gpu_blocks_while_its_hs_read_runs(connector, successor):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    pending = begin_read(connector, attempt)
    connector.bind_connector_metadata(
        joint_metadata(
            omni_retired={attempt.req_id},
            omni_cancelled={attempt.req_id},
            omni_finished=set() if successor else {attempt.req_id},
            omni_attempts={attempt.req_id: successor} if successor else {},
            requests=[],
        )
    )
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    first = connector.get_transfer_results(set())
    # The native copy has drained, so an abort can free its destination GPU
    # blocks now. A newer attempt for the same request never receives it.
    assert first.finished_recving == (set() if successor else {attempt.req_id})
    assert first.failed_recving == set()
    assert not pending.future.done()
    assert connector._reserved_bytes == pending.reserved_bytes
    connector._read_executor.run()
    second = connector.get_transfer_results(set())
    assert second.finished_recving == set()
    assert second.failed_recving == set()
    assert connector._reserved_bytes == 0
    assert not connector._reads
    assert attempt.rows is None


@pytest.mark.parametrize(("batch_bytes", "store_calls"), [(16 * 1024 * 1024, [4]), (96, [2, 2])])
def test_hs_read_fetches_objects_and_records_in_batches(connector, monkeypatch, batch_bytes, store_calls):
    monkeypatch.setattr(connector_module, "_READ_BATCH_BYTES", batch_bytes)
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    begin_read(connector, attempt)
    connector._read_executor.run()
    assert connector.connector_worker.store.batch_reads == store_calls
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    assert connector.get_transfer_results(set()).finished_recving == {attempt.req_id}
    restored = attempt.rows.append(8, captures(8, 9))
    assert torch.equal(restored["embedding"], captures(0, 9)["embedding"])
    assert torch.equal(restored["hidden"], captures(0, 9)["hidden"])


def test_online_connector_reset_is_rejected(connector):
    connector._role = KVConnectorRole.SCHEDULER
    connector.connector_scheduler = Mock(spec=MooncakeStoreScheduler)
    assert connector.reset_cache() is False
    connector.connector_scheduler.reset_store.assert_not_called()
    connector._role = KVConnectorRole.WORKER
    assert connector.reset_cache() is None


def namespace_for(monkeypatch, config, *, version="5.19.0", revision="pinned-model-revision"):
    monkeypatch.setattr(transformers.configuration_utils, "__version__", version)
    settings = MooncakeConfig(config_file="unused.json", namespace="qwen-test", model_revision=revision)
    spec = AttentionSpec(block_size=16, num_kv_heads=4, head_size=128, dtype=torch.bfloat16)
    return cache_namespace(settings, config, config.talker_config.accept_hidden_layer, torch.bfloat16, spec, "LBHNC")


def loaded_from(path):
    config = Qwen3OmniMoeConfig()
    for owner in (config, config.thinker_config, config.thinker_config.text_config):
        owner._name_or_path = path
    return config


def test_namespace_ignores_load_path_and_transformers_version(monkeypatch):
    local = namespace_for(monkeypatch, loaded_from("/models/qwen3-omni"))
    snapshot = "/root/.cache/huggingface/hub/models--Qwen--Qwen3-Omni-30B-A3B-Instruct/snapshots/26291f7"
    assert namespace_for(monkeypatch, loaded_from(snapshot), version="5.19.1") == local
    assert namespace_for(monkeypatch, loaded_from("/models/qwen3-omni"), revision="other-revision") != local
    nested = loaded_from("/models/qwen3-omni")
    nested.thinker_config.text_config.num_hidden_layers -= 1
    assert namespace_for(monkeypatch, nested) != local
    layer = loaded_from("/models/qwen3-omni")
    layer.talker_config.accept_hidden_layer += 1
    assert namespace_for(monkeypatch, layer) != local


BLOCK16_KV_CONFIG = KVCacheConfig(
    num_blocks=16,
    kv_cache_tensors=[],
    kv_cache_layout="LBHNC",
    kv_cache_groups=[
        _full_attention_group("layer", AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16))
    ],
)


class LookupRpcGate:
    """Replaces only the Store RPC of the real lookup client until released."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.rpcs: list[int] = []
        self.result = MooncakeLookupResult(0)

    def __call__(self, num_tokens, block_hashes, deadline):
        self.rpcs.append(num_tokens)
        # Bounded so that a failing test cannot leave the client's worker blocked.
        self.release.wait(timeout=10)
        return self.result


def lookup_scheduler(vllm_config, kv_cache_config):
    """The pinned scheduler's lookup path and real client, without its store coordinator."""
    options = vllm_config.kv_transfer_config.kv_connector_extra_config
    scheduler = MooncakeStoreScheduler.__new__(MooncakeStoreScheduler)
    # Same option defaults as the pinned constructor.
    scheduler.enable_lookup = options.get("enable_lookup", True)
    scheduler.lookup_async = options.get("lookup_async", False)
    scheduler.load_async = options.get("load_async", True)
    scheduler.enable_partial_hash_hits = False
    scheduler._block_size = next(iter(kv_cache_config.kv_cache_groups[0].kv_cache_specs.values())).block_size
    scheduler._hash_block_size = scheduler._block_size
    scheduler.client = LookupKeyClient(vllm_config)
    scheduler._load_failed_req_ids = set()
    scheduler.load_specs = {}
    return scheduler


def scheduler_role_config():
    checkpoint = Qwen3OmniMoeConfig()
    thinker = checkpoint.thinker_config
    settings = {"config_file": "unused.json", "namespace": "qwen-test", "model_revision": "pinned-model-revision"}
    return ServingConfigSeam(
        kv_transfer_config=KVTransferConfig(
            kv_connector="OmniMooncakeStoreConnector",
            kv_load_failure_policy="recompute",
            kv_role="kv_both",
            kv_connector_extra_config={"omni_mooncake": settings},
        ),
        model_config=ModelConfigSeam(
            hf_config=thinker, hf_text_config=thinker.text_config, _qwen3_omni_handoff_config=checkpoint
        ),
    )


@pytest.fixture
def scheduler_role(monkeypatch):
    """Patch the platform and the client's IPC path for scheduler-role construction."""
    monkeypatch.setattr(connector_module, "current_platform", PlatformSeam(cuda=True))
    # The real client connects its ZMQ socket lazily; keep the IPC path short.
    monkeypatch.setenv("VLLM_RPC_BASE_PATH", "/tmp")
    return monkeypatch


@pytest.fixture
def lookup_connector(scheduler_role):
    """A scheduler-role connector from its constructor, using the pinned lookup client."""
    scheduler_role.setattr(connector_module, "JointStoreScheduler", lookup_scheduler)
    connector = OmniMooncakeStoreConnector(scheduler_role_config(), KVConnectorRole.SCHEDULER, BLOCK16_KV_CONFIG)
    client = connector.connector_scheduler.client
    gate = LookupRpcGate()
    # lookup(), discard() and the executor stay those of the pinned client.
    scheduler_role.setattr(client, "_lookup", gate)
    yield connector, gate
    gate.release.set()
    client.close()


def test_scheduler_role_uses_the_pinned_async_lookup_client(lookup_connector):
    connector, _ = lookup_connector
    options = connector._kv_transfer_config.kv_connector_extra_config
    assert options["lookup_async"] is True
    assert options["load_async"] is True
    assert options["cache_prefix"] == connector.namespace
    assert connector.connector_scheduler.lookup_async
    assert type(connector.connector_scheduler.client) is LookupKeyClient


def test_namespace_isolates_resolved_physical_kv_layouts(scheduler_role):
    scheduler_role.setattr(connector_module, "JointStoreScheduler", lookup_scheduler)
    # Use the resolved config, not the environment that selected it.
    scheduler_role.setenv("VLLM_KV_CACHE_LAYOUT", "LBHNC")
    namespaces = []
    for layout in ("LBHNC", "LBHNC", "LBNHC"):
        kv_config = replace(BLOCK16_KV_CONFIG, kv_cache_layout=layout)
        connector = OmniMooncakeStoreConnector(scheduler_role_config(), KVConnectorRole.SCHEDULER, kv_config)
        try:
            namespaces.append(connector.namespace)
            # Native KV and the captures must use the same identity.
            assert connector._kv_transfer_config.kv_connector_extra_config["cache_prefix"] == connector.namespace
        finally:
            connector.connector_scheduler.client.close()
    assert namespaces[0] == namespaces[1]
    assert namespaces[0] != namespaces[2]
    block_hash = b"same-prompt-block"
    assert hs_key(namespaces[0], block_hash) != hs_key(namespaces[2], block_hash)


def test_hs_layer_comes_from_the_full_checkpoint_config(scheduler_role):
    scheduler_role.setattr(connector_module, "JointStoreScheduler", lookup_scheduler)
    checkpoint = Qwen3OmniMoeConfig()
    checkpoint.talker_config.accept_hidden_layer = 7
    loads = []

    def load_outer_hf_config(model):
        loads.append(model)
        return checkpoint

    scheduler_role.setattr(connector_module, "load_outer_hf_config", load_outer_hf_config)
    namespaces = []
    for handoff in (checkpoint, None):
        config = scheduler_role_config()
        config.model_config._qwen3_omni_handoff_config = handoff
        connector = OmniMooncakeStoreConnector(config, KVConnectorRole.SCHEDULER, BLOCK16_KV_CONFIG)
        try:
            assert connector.hidden_layer == 7
            namespaces.append(connector.namespace)
        finally:
            connector.connector_scheduler.client.close()
    assert loads == [config.model_config]
    assert namespaces[0] == namespaces[1]


def test_unresolved_kv_layout_is_rejected_before_namespace_creation(scheduler_role):
    namespace = Mock(side_effect=AssertionError("must reject unresolved layout before creating its namespace"))
    worker = Mock()
    scheduler_role.setattr(connector_module, "cache_namespace", namespace)
    scheduler_role.setattr(connector_module, "JointStoreWorker", worker)
    config = scheduler_role_config()
    kv_config = replace(BLOCK16_KV_CONFIG, kv_cache_layout=None)
    with pytest.raises(ValueError, match="resolved physical KV cache layout"):
        OmniMooncakeStoreConnector(config, KVConnectorRole.WORKER, kv_config)
    namespace.assert_not_called()
    worker.assert_not_called()
    assert "cache_prefix" not in config.kv_transfer_config.kv_connector_extra_config


@pytest.mark.parametrize("change", ["two_lookup_workers", "synchronous_lookup"])
def test_constructor_rejects_lookup_clients_that_break_the_stall_guard(scheduler_role, change):
    clients = []

    def changed_scheduler(vllm_config, kv_cache_config):
        scheduler = lookup_scheduler(vllm_config, kv_cache_config)
        clients.append(scheduler.client)
        if change == "two_lookup_workers":
            scheduler.client.executor.shutdown()
            scheduler.client.executor = ThreadPoolExecutor(max_workers=2)
        else:
            scheduler.lookup_async = False
        return scheduler

    scheduler_role.setattr(connector_module, "JointStoreScheduler", changed_scheduler)
    try:
        with pytest.raises(ValueError, match="one at a time"):
            OmniMooncakeStoreConnector(scheduler_role_config(), KVConnectorRole.SCHEDULER, BLOCK16_KV_CONFIG)
    finally:
        for client in clients:
            client.close()


def wait_for_lookup(connector, request, timeout=5.0):
    deadline = time.monotonic() + timeout
    while (result := connector.get_num_new_matched_tokens(request, 0))[0] is None:
        assert time.monotonic() < deadline, "the lookup did not finish"
        time.sleep(0.001)
    return result


def test_resumed_request_hit_stops_at_its_prompt(lookup_connector):
    # A preempted request resumes with its generated tokens, which the pinned
    # lookup also covers. A longer stored prefix can then match past the
    # prompt, but restored HS covers prompt rows only.
    connector, gate = lookup_connector
    gate.result = MooncakeLookupResult(48, (TailKeyBoundary(0, 48),))
    gate.release.set()
    resumed = Request("resumed", list(range(32)), SamplingParams(max_tokens=32), None)
    resumed.append_output_token_ids(list(range(100, 117)))
    assert (resumed.num_prompt_tokens, resumed.num_tokens) == (32, 49)
    assert wait_for_lookup(connector, resumed) == (32, True)
    spec = connector.connector_scheduler.load_specs["resumed"]
    assert spec.kvpool_cached_tokens == 32
    assert spec.tail_key_boundaries == (TailKeyBoundary(0, 32),)


def test_resumed_request_without_a_whole_prompt_block_drops_hit(lookup_connector):
    connector, gate = lookup_connector
    gate.result = MooncakeLookupResult(16, (TailKeyBoundary(0, 16),))
    gate.release.set()
    resumed = Request("resumed", list(range(10)), SamplingParams(max_tokens=32), None)
    resumed.append_output_token_ids(list(range(100, 117)))
    assert wait_for_lookup(connector, resumed) == (0, False)
    assert resumed.request_id not in connector.connector_scheduler.load_specs


def test_lookup_timeout_is_a_miss_until_the_lookup_queue_drains(lookup_connector):
    connector, gate = lookup_connector
    slow = Request("slow", list(range(32)), SamplingParams(max_tokens=1), None)
    queued = Request("queued", list(range(32)), SamplingParams(max_tokens=1), None)
    assert connector.get_num_new_matched_tokens(slow, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(queued, 0) == (None, False)
    # Age the stalled lookup past its deadline instead of sleeping.
    connector._lookup_started[slow.request_id] -= connector.settings.load_timeout_seconds
    assert connector.get_num_new_matched_tokens(slow, 0) == (0, False)
    # A lookup queued behind the stalled reply is cancelled, not waited for.
    assert connector.get_num_new_matched_tokens(queued, 0) == (0, False)
    assert connector.connector_scheduler.client._lookups == {}
    assert gate.rpcs == [32]
    gate.release.set()
    connector._lookup_probe.result(timeout=5)
    # Once the stalled reply returns, lookups reach the Store again; the
    # timed-out request keeps computing without the cache.
    assert wait_for_lookup(connector, queued) == (0, False)
    assert connector.get_num_new_matched_tokens(slow, 0) == (0, False)
    assert gate.rpcs == [32, 32]


def ar_scheduler(connector):
    """Production AR scheduler and KV allocator; only lookups reach the connector."""
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=64,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        recompute_preemption="fail",
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=64, max_num_seqs=4, max_num_batched_tokens=128, is_encoder_decoder=False
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 16
    scheduler = OmniARScheduler(config, BLOCK16_KV_CONFIG, Mock(spec=StructuredOutputManager), 16)
    native = Mock(spec=KVConnectorBase_V1)
    native.requires_kv_delivery = False
    native.get_num_new_matched_tokens.side_effect = connector.get_num_new_matched_tokens
    native.has_pending_block_frees.return_value = False
    native.has_pending_push_work.return_value = False
    native.request_finished.return_value = (False, None)
    native.build_connector_meta.return_value = None
    native.take_events.return_value = ()
    native.get_kv_connector_stats.return_value = None
    scheduler.connector = native
    return scheduler


def sampled(*requests):
    ids = [request.request_id for request in requests]
    return ModelRunnerOutput(
        req_ids=ids,
        sampled_token_ids=[[1] for _ in ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_stalled_lookup_does_not_delay_a_decoding_request(lookup_connector):
    connector, gate = lookup_connector
    scheduler = ar_scheduler(connector)
    decoding = Request("decoding", list(range(8)), SamplingParams(max_tokens=16), None)
    scheduler.add_request(decoding)
    step = scheduler.schedule()
    # Shorter than one block, so this request never queries the Store.
    assert step.num_scheduled_tokens == {"decoding": 8}
    scheduler.update_from_output(step, sampled(decoding))

    stalled = Request("stalled", list(range(32)), SamplingParams(max_tokens=1), None)
    scheduler.add_request(stalled)
    for _ in range(2):
        started = time.monotonic()
        step = scheduler.schedule()
        # A synchronous lookup would hold this step until the Store replied.
        assert time.monotonic() - started < 5
        assert step.num_scheduled_tokens == {"decoding": 1}
        scheduler.update_from_output(step, sampled(decoding))
    assert gate.rpcs == [32]

    # Past its deadline, the stalled request computes its whole prompt. A
    # request arriving during the stall does not queue behind it.
    connector._lookup_started[stalled.request_id] -= connector.settings.load_timeout_seconds
    arriving = Request("arriving", list(range(32)), SamplingParams(max_tokens=1), None)
    scheduler.add_request(arriving)
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"decoding": 1, "stalled": 32, "arriving": 32}
    assert gate.rpcs == [32]


def test_rejected_connector_reset_fails_the_scheduler_reset(lookup_connector):
    connector, _ = lookup_connector
    scheduler = ar_scheduler(connector)
    scheduler.connector.reset_cache.side_effect = connector.reset_cache
    # A local reset still succeeds; a connector reset reaches the caller as a
    # failure, which AsyncOmni and the HTTP endpoint report unchanged.
    assert scheduler.reset_prefix_cache() is True
    assert scheduler.reset_prefix_cache(reset_connector=True) is False


@dataclass
class RendererSeam:
    """The renderer state that BaseRenderer._process_mm_uuids reads."""

    model_config: ModelConfigSeam
    config: ServingConfigSeam

    def _validate_mm_uuids(self, *_args: object) -> None:
        """These tests check only the generated names."""


def media_names(*, mm_processor_cache_gb):
    """Names the pinned renderer gives one audio clip that has no explicit UUID."""
    model_config = ModelConfigSeam(multimodal_config=MultiModalConfig(mm_processor_cache_gb=mm_processor_cache_gb))
    renderer = RendererSeam(model_config, ServingConfigSeam(KVTransferConfig(), model_config=model_config))
    audio = [np.zeros(16000, dtype=np.float32)]
    items = MultiModalDataItems({"audio": AudioProcessorItems(audio)})
    return BaseRenderer._process_mm_uuids(renderer, {"audio": audio}, items, {}, "renderer0-mm-1").get("audio")


def test_pinned_renderer_names_media_per_request_only_without_its_processor_cache():
    # The premise of the startup guard. Unnamed media are hashed by content
    # later, in the multimodal processor.
    assert media_names(mm_processor_cache_gb=4) is None
    # With local prefix caching off as well, the name is a process-local
    # counter. A restarted server issues it again for different media, so a
    # stored prefix must never be keyed by it.
    assert media_names(mm_processor_cache_gb=0) == ["renderer0-mm-1-audio-0"]


def test_lookup_reports_blocks_with_kv_and_those_without_hs(monkeypatch):
    worker = joint_worker(max_hs_tokens=20)
    hashes = [b"a", b"b", b"c"]
    for block_hash in hashes[:2]:
        worker.store.objects[hs_key("ns", block_hash)] = b"hs"
        worker.store.objects[hs_key("ns", block_hash) + ":ready"] = b"ready"
    native = [MooncakeLookupResult(12, (TailKeyBoundary(0, 12),)), MooncakeLookupResult(0), MooncakeLookupResult(12)]
    monkeypatch.setattr(MooncakeStoreWorker, "lookup", lambda *_: native.pop(0))
    assert worker.lookup(12, hashes).hit_length == 8
    assert worker.lookup(12, hashes).hit_length == 0
    worker.store.batch_is_exist = Mock(side_effect=RuntimeError("store unavailable"))
    assert worker.lookup(12, hashes).hit_length == 0
    # Three blocks had KV and one of them no HS; a miss; a failed HS query.
    assert recorded(worker, "joint_lookup") == [(3, 0, "partial_failure", 1), (0, 0, "ok", 0), (3, 0, "error", 3)]


@pytest.mark.parametrize("outcome", ["ok", "hs_error", "kv_error", "timeout", "rejected", "cancelled"])
def test_load_outcome_is_reported_once_with_its_reason(connector, monkeypatch, outcome):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    if outcome == "hs_error":
        del connector.connector_worker.store.objects[hs_key(connector.namespace, attempt.hashes[0])]
    elif outcome == "rejected":
        connector.settings = replace(connector.settings, max_hs_bytes=1)
    pending = begin_read(connector, attempt)
    if outcome == "timeout":
        pending.deadline = time.monotonic() - 1
    elif outcome == "kv_error":
        monkeypatch.setattr(MooncakeStoreConnector, "get_block_ids_with_load_errors", lambda _self: {11})
    elif outcome == "cancelled":
        connector.bind_connector_metadata(
            joint_metadata(
                omni_retired={attempt.req_id},
                omni_cancelled={attempt.req_id},
                omni_finished={attempt.req_id},
                omni_attempts={},
                requests=[],
            )
        )
    if pending.future is not None:
        connector._read_executor.run()
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    connector.get_transfer_results(set())
    # A later poll must not report the same attempt again.
    connector.get_transfer_results(set())
    assert not connector._reads
    # Two blocks of four rows, 24 bytes per row. Only a completed load restores
    # them, and only a failed load leaves them to be recomputed.
    restored = 192 if outcome == "ok" else 0
    recomputed = 0 if outcome in ("ok", "cancelled") else 2
    assert recorded(connector.connector_worker, "joint_load") == [(2, restored, outcome, recomputed)]
    # The read itself is reported separately: a load can fail after a good read.
    reads = {"rejected": [], "hs_error": [(4, 0, "error", 4)], "cancelled": [(4, 0, "cancelled", 0)]}
    assert recorded(connector.connector_worker, "hs_get") == reads.get(outcome, [(4, 192, "ok", 0)])


def test_save_reports_writes_and_blocks_left_without_completion_records(connector):
    attempt = install_attempt(connector)
    connector.settings = replace(connector.settings, load_timeout_seconds=0.05)
    worker = connector.connector_worker
    # Only the first block's KV object ever appears.
    worker.store.objects[kv_key(attempt.hashes[0])] = b"kv"
    connector._save_hs(PendingSave(attempt, [(0, 4, captures(0, 4)), (4, 8, captures(4, 8))], 0))
    assert recorded(worker, "hs_put") == [(2, 192, "ok", 0)]
    assert recorded(worker, "hs_commit") == [(2, 0, "partial_failure", 1)]
    assert hs_key(connector.namespace, attempt.hashes[1]) + ":ready" not in worker.store.objects


def test_failed_and_dropped_saves_are_reported(connector):
    attempt = install_attempt(connector, prompt_len=13)
    worker = connector.connector_worker
    worker.store.fail_put.add(hs_key(connector.namespace, attempt.hashes[0]))
    for start in (0, 4):
        connector.capture_step(attempt.req_id, attempt.token, start, 13, captures(start, start + 4))
    assert connector._save_executor.run(0).result() is False
    # The failed save wrote nothing, so it has no completion records to wait
    # for, and its queued successor never runs.
    assert recorded(worker, "hs_put") == [(1, 0, "partial_failure", 1), (1, 0, "skipped", 1)]
    assert recorded(worker, "hs_commit") == []
    connector.get_transfer_results(set())
    # A full save queue skips another request's blocks before they are queued.
    other = install_attempt(connector, req_id="other", token="other")
    connector.settings = replace(connector.settings, max_pending_transfers=1)
    connector._saves[Future()] = PendingSave(attempt, [], 0)
    connector.capture_step(other.req_id, other.token, 0, 9, captures(0, 4))
    assert recorded(worker, "hs_put")[2:] == [(1, 0, "skipped", 1)]


def test_scheduler_reports_how_long_requests_waited_for_lookup(lookup_connector):
    connector, gate = lookup_connector
    slow = Request("slow", list(range(32)), SamplingParams(max_tokens=1), None)
    arriving = Request("arriving", list(range(32)), SamplingParams(max_tokens=1), None)
    answered = Request("answered", list(range(32)), SamplingParams(max_tokens=1), None)
    assert connector.get_num_new_matched_tokens(slow, 0) == (None, False)
    assert connector.get_kv_connector_stats() is None
    connector._lookup_started[slow.request_id] -= connector.settings.load_timeout_seconds
    assert connector.get_num_new_matched_tokens(slow, 0) == (0, False)
    # A request that arrives during the stall is a miss without a lookup.
    assert connector.get_num_new_matched_tokens(arriving, 0) == (0, False)
    gate.release.set()
    connector._lookup_probe.result(timeout=5)
    assert wait_for_lookup(connector, answered) == (0, False)
    stats = connector.get_kv_connector_stats()
    waits = stats.data["lookup_wait"]
    assert [(wait["status"], wait["num_failed_keys"]) for wait in waits] == [("timeout", 1), ("skipped", 1), ("ok", 0)]
    assert waits[0]["duration_seconds"] >= connector.settings.load_timeout_seconds
    # Handing the records over leaves nothing to report twice.
    assert connector.get_kv_connector_stats() is None


def test_two_level_configuration_accepts_content_hashed_local_cache(supported_config):
    config, kv_config = supported_config
    config.cache_config.enable_prefix_caching = True
    config.model_config.multimodal_config = MultiModalConfig(mm_processor_cache_gb=0)
    OmniMooncakeStoreConnector._validate_supported(config, kv_config)


def test_full_local_hit_never_issues_store_lookup(connector):
    connector.local_prefix_caching = True
    connector.connector_scheduler.reused_tokens = {}
    connector.connector_scheduler.client.lookup = Mock(side_effect=AssertionError("unexpected Store lookup"))
    request = SimpleNamespace(request_id="hot", num_prompt_tokens=9, num_tokens=9, block_hashes=[b"a", b"b"])
    assert connector.get_num_new_matched_tokens(request, 8) == (0, False)
    assert connector._local_tokens == {"hot": 8}
    assert connector.connector_scheduler.reused_tokens == {"hot": 8}


def test_mixed_lookup_only_queries_suffix_and_translates_native_boundaries(connector):
    connector.local_prefix_caching = True
    connector.connector_scheduler.reused_tokens = {}
    lookup = connector.connector_scheduler.client.lookup = Mock(
        return_value=MooncakeLookupResult(8, (TailKeyBoundary(0, 8),))
    )
    request = SimpleNamespace(
        request_id="mixed",
        num_prompt_tokens=17,
        num_tokens=17,
        block_hashes=[b"local", b"external-1", b"external-2", b"missing"],
    )
    assert connector.get_num_new_matched_tokens(request, 4) == (8, True)
    lookup.assert_called_once_with("mixed", 13, request.block_hashes[1:], non_block=True)
    spec = connector.connector_scheduler.load_specs["mixed"]
    assert (spec.vllm_cached_tokens, spec.kvpool_cached_tokens) == (4, 12)
    assert spec.tail_key_boundaries == (TailKeyBoundary(0, 12),)
    assert connector.connector_scheduler.reused_tokens["mixed"] == 12


def test_changed_local_boundary_discards_pending_suffix_lookup(connector):
    connector.local_prefix_caching = True
    connector.connector_scheduler.reused_tokens = {}
    connector.connector_scheduler.client.lookup = Mock(return_value=None)
    request = SimpleNamespace(
        request_id="mixed", num_prompt_tokens=17, num_tokens=17, block_hashes=[b"a", b"b", b"c", b"d"]
    )
    assert connector.get_num_new_matched_tokens(request, 8) == (None, False)
    assert connector.get_num_new_matched_tokens(request, 4) == (None, False)
    assert connector.connector_scheduler.client.discarded == ["mixed"]
    assert connector.connector_scheduler.client.lookup.call_args.args[2] == request.block_hashes[1:]


def test_mixed_load_ignores_evicted_store_local_rows_and_promotes_before_completion(connector):
    connector.local_prefix_caching = True
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    local_key = hs_key(connector.namespace, attempt.hashes[0])
    connector.connector_worker.store.objects.pop(local_key)
    connector.connector_worker.store.objects.pop(local_key + ":ready")
    promoted = []
    connector.set_prefix_cache_promoter(lambda ids, rows: promoted.append((ids, rows)))
    pending = begin_read(connector, attempt, local_tokens=4)
    assert _source_tokens(connector, attempt.req_id)["external_tokens"] == 0
    assert pending.block_ids == frozenset({12})
    assert pending.reserved_bytes == 3 * 4 * connector._row_bytes + connector_module._HS_HEADER_ALLOWANCE
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    assert not connector.get_transfer_results(set()).finished_recving
    connector._read_executor.run()
    result = connector.get_transfer_results(set())
    assert result.finished_recving == {attempt.req_id}
    assert not result.failed_recving
    assert promoted[0][0] == [12]
    assert torch.equal(promoted[0][1]["hidden"], captures(4, 8)["hidden"])
    assert connector.connector_worker.store.batch_reads == [2]
    assert _source_tokens(connector, attempt.req_id)["external_tokens"] == 4


@pytest.mark.parametrize("failure", ["missing", "promotion"])
def test_failed_mixed_load_does_not_publish_or_touch_local_rows(connector, failure):
    connector.local_prefix_caching = True
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    local_rows = captures(0, 4)
    touched = []

    def promote(ids, rows):
        touched.extend(ids)
        raise ValueError("injected pool failure")

    connector.set_prefix_cache_promoter(promote)
    if failure == "missing":
        connector.connector_worker.store.objects.pop(hs_key(connector.namespace, attempt.hashes[1]))
    begin_read(connector, attempt, local_tokens=4)
    connector._read_executor.run()
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    result = connector.get_transfer_results(set())
    assert result.failed_recving == result.finished_recving == {attempt.req_id}
    assert touched == ([] if failure == "missing" else [12])
    assert torch.equal(local_rows["hidden"], captures(0, 4)["hidden"])
    assert _source_tokens(connector, attempt.req_id)["external_tokens"] == 0
    assert connector._reserved_bytes == 0


def test_two_level_capture_stages_only_computed_blocks_and_leaves_merge_to_pool(connector):
    connector.local_prefix_caching = True
    attempt = install_attempt(connector, prompt_len=13)
    attempt.local_tokens, attempt.external_tokens = 4, 4
    output = connector.capture_step(attempt.req_id, attempt.token, 8, 13, captures(8, 13))
    assert torch.equal(output["hidden"], captures(8, 13)["hidden"])
    assert _source_tokens(connector, attempt.req_id) == {
        "local_tokens": 4,
        "external_tokens": 4,
        "recomputed_tokens": 5,
    }
    save = next(iter(connector._saves.values()))
    assert [(start, end) for start, end, _ in save.blocks] == [(8, 12)]
    assert recorded(connector.connector_worker, "prefix_tokens") == [
        (4, 0, "local", 0),
        (4, 0, "external", 0),
        (5, 0, "recomputed", 0),
    ]


def test_replayed_final_loaded_token_is_counted_as_compute_once(connector):
    connector.local_prefix_caching = True
    attempt = install_attempt(connector, prompt_len=8)
    attempt.external_tokens = 8
    output = connector.capture_step(attempt.req_id, attempt.token, 7, 8, captures(7, 9))
    assert torch.equal(output["hidden"], captures(7, 9)["hidden"])
    assert _source_tokens(connector, attempt.req_id) == {
        "local_tokens": 0,
        "external_tokens": 7,
        "recomputed_tokens": 1,
    }
    assert not connector._saves


@pytest.mark.parametrize(
    "prompt_len, expected_suffix", [(33, []), (49, list(range(32, 48)))], ids=["no-new-block", "one-new-block"]
)
def test_build_connector_meta_saves_only_new_blocks_after_mixed_hit(
    connector, monkeypatch, prompt_len, expected_suffix
):
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=True)
    config.kv_transfer_config = KVTransferConfig(kv_connector="OmniMooncakeStoreConnector", kv_role="kv_both")
    config.kv_events_config = KVEventsConfig(enable_kv_cache_events=True)
    client = Mock(spec=LookupKeyClient)
    client.lookup.return_value = MooncakeLookupResult(16)
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler.LookupKeyClient", lambda _: client
    )
    connector.connector_scheduler = JointStoreScheduler(config, BLOCK16_KV_CONFIG)
    connector.block_size = 16
    connector.local_prefix_caching = True
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    connector.bind_kv_cache_manager(Mock(spec=KVCacheManager))

    prompt = list(range(prompt_len))
    request = Request("mixed", prompt, SamplingParams(max_tokens=1), None)
    request.block_hashes.extend([b"local", b"external", b"new"][: prompt_len // 16])
    blocks = KVCacheBlocks((pool.get_new_blocks((prompt_len + 15) // 16),))
    assert connector.get_num_new_matched_tokens(request, 16) == (16, True)
    connector.update_state_after_alloc(request, blocks, 16)
    (load,) = connector.build_connector_meta(SchedulerOutput.make_empty()).requests
    assert load.load_spec == LoadSpec(vllm_cached_tokens=16, kvpool_cached_tokens=32, can_load=True)
    assert not load.can_save

    request.num_computed_tokens = 32
    block_ids = blocks.get_block_ids(packed=True)
    step = SchedulerOutput.make_empty()
    step.scheduled_new_reqs = [NewRequestData.from_request(request, block_ids, prefill_token_ids=prompt)]
    step.num_scheduled_tokens = {"mixed": prompt_len - 32}
    step.total_num_scheduled_tokens = prompt_len - 32
    step.kv_connector_block_state = KVConnectorBlockState({"mixed"}, lambda _: block_ids, {})
    (save,) = connector.build_connector_meta(step).requests

    assert (save.token_ids_start, save.token_len_chunk) == (32, 32 + len(expected_suffix))
    assert save.token_ids == expected_suffix
    assert save.can_save == bool(expected_suffix)
    assert (save.store_job_id is not None) == bool(expected_suffix)


def test_failed_mixed_load_saves_recomputed_suffix_when_local_prefix_is_kept(connector, monkeypatch):
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=True)
    config.kv_transfer_config = KVTransferConfig(kv_connector="OmniMooncakeStoreConnector", kv_role="kv_both")
    config.kv_events_config = KVEventsConfig(enable_kv_cache_events=True)
    client = Mock(spec=LookupKeyClient)
    client.lookup.return_value = MooncakeLookupResult(16)
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler.LookupKeyClient", lambda _: client
    )
    connector.connector_scheduler = JointStoreScheduler(config, BLOCK16_KV_CONFIG)
    connector.block_size = 16
    connector.local_prefix_caching = True
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    connector.bind_kv_cache_manager(Mock(spec=KVCacheManager))

    prompt = list(range(49))
    request = Request("mixed", prompt, SamplingParams(max_tokens=1), None)
    request.block_hashes.extend([b"local", b"external", b"new"])
    blocks = KVCacheBlocks((pool.get_new_blocks(4),))
    assert connector.get_num_new_matched_tokens(request, 16) == (16, True)
    connector.update_state_after_alloc(request, blocks, 16)
    connector.build_connector_meta(SchedulerOutput.make_empty())
    assert connector.connector_scheduler.reused_tokens == {"mixed": 32}

    connector.update_connector_output(KVConnectorOutput(failed_recving={"mixed", "retired"}))
    assert connector.connector_scheduler.reused_tokens == {"mixed": 16}

    request.num_computed_tokens = 16
    block_ids = blocks.get_block_ids(packed=True)
    step = SchedulerOutput.make_empty()
    step.scheduled_new_reqs = [NewRequestData.from_request(request, block_ids, prefill_token_ids=prompt)]
    step.num_scheduled_tokens = {"mixed": 33}
    step.total_num_scheduled_tokens = 33
    step.kv_connector_block_state = KVConnectorBlockState({"mixed"}, lambda _: block_ids, {})
    (save,) = connector.build_connector_meta(step).requests

    assert (save.token_ids_start, save.token_len_chunk) == (16, 48)
    assert save.token_ids == list(range(16, 48))
    assert save.can_save


def test_native_save_cursor_starts_after_reused_blocks_without_rewinding(monkeypatch):
    worker = JointStoreWorker.__new__(JointStoreWorker)
    worker.kv_send_thread = SimpleNamespace(done_task_lock=threading.Lock(), _saved_offset={"ongoing": 12})
    metadata = MooncakeStoreConnectorMetadata(set(), set())
    metadata.requests = [
        ReqMeta("first", 12, ([1, 2, 3],), [], can_save=True, token_ids_start=8),
        ReqMeta("ongoing", 16, ([1, 2, 3, 4],), [], can_save=True, token_ids_start=8),
    ]
    monkeypatch.setattr(MooncakeStoreWorker, "wait_for_save", lambda self, meta: None)
    worker.wait_for_save(metadata)
    assert worker.kv_send_thread._saved_offset == {"first": 8, "ongoing": 12}


@pytest.mark.parametrize("cancel", [False, True])
def test_promotion_does_not_hold_capture_lock_and_rechecks_attempt(connector, cancel):
    connector.local_prefix_caching = True
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)

    def promote(ids, rows):
        acquired = threading.Event()

        def capture_peer():
            with connector._lock:
                acquired.set()

        peer = threading.Thread(target=capture_peer)
        peer.start()
        try:
            assert acquired.wait(2), "promotion held the capture lock"
        finally:
            peer.join(timeout=2)
        if cancel:
            attempt.cancelled = True
            connector._attempts[attempt.req_id] = Attempt(attempt.req_id, "successor", attempt.prompt_len)

    connector.set_prefix_cache_promoter(promote)
    begin_read(connector, attempt, local_tokens=4)
    connector._read_executor.run()
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    result = connector.get_transfer_results(set())
    assert result.finished_recving == (set() if cancel else {attempt.req_id})
    assert _source_tokens(connector, attempt.req_id)["external_tokens"] == (0 if cancel else 4)
    assert connector._reserved_bytes == 0


def test_combined_aligned_prompt_keeps_final_block_for_compute(connector):
    connector.local_prefix_caching = True
    connector.connector_scheduler.reused_tokens = {}
    lookup = connector.connector_scheduler.client.lookup = Mock(
        return_value=MooncakeLookupResult(12, (TailKeyBoundary(0, 12),))
    )
    request = SimpleNamespace(
        request_id="mixed",
        num_prompt_tokens=16,
        num_tokens=16,
        block_hashes=[b"local", b"external-1", b"external-2", b"tail"],
    )
    assert connector.get_num_new_matched_tokens(request, 4) == (8, True)
    spec = connector.connector_scheduler.load_specs["mixed"]
    assert (spec.vllm_cached_tokens, spec.kvpool_cached_tokens) == (4, 12)
    assert spec.tail_key_boundaries == (TailKeyBoundary(0, 12),)

    request.request_id = "next"
    assert connector.get_num_new_matched_tokens(request, 12) == (0, False)
    assert lookup.call_count == 1


def test_resumed_local_hit_counts_only_prompt_rows(connector):
    connector.local_prefix_caching = True
    attempt = install_attempt(connector, prompt_len=9)
    attempt.local_tokens = 12
    connector.capture_step(attempt.req_id, attempt.token, 12, 9, captures(12, 13))
    assert _source_tokens(connector, attempt.req_id) == {
        "local_tokens": 9,
        "external_tokens": 0,
        "recomputed_tokens": 0,
    }
    assert not connector._saves


def test_internal_pool_write_failure_is_not_reported_as_recoverable_load(connector, monkeypatch):
    from vllm_omni.core.prefix_cache.interface import PrefixCacheConfig
    from vllm_omni.core.prefix_cache.manager import OmniPrefixCacheManager

    connector.local_prefix_caching = True
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    manager = OmniPrefixCacheManager(PrefixCacheConfig(num_blocks=16, block_size=4), eager=True)
    connector.set_prefix_cache_promoter(manager.promote_blocks)

    def broken_write(*args):
        raise RuntimeError("injected local pool writer failure")

    monkeypatch.setattr(manager._pool, "write", broken_write)
    begin_read(connector, attempt, local_tokens=4)
    connector._read_executor.run()
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    try:
        with pytest.raises(RuntimeError, match="local pool writer failure"):
            connector.get_transfer_results(set())
        assert not recorded(connector.connector_worker, "joint_load")
    finally:
        manager.shutdown()


def test_missing_local_pool_binding_is_a_configuration_error(connector):
    connector.local_prefix_caching = True
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    begin_read(connector, attempt, local_tokens=4)
    connector._read_executor.run()
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    with pytest.raises(RuntimeError, match="not initialized"):
        connector.get_transfer_results(set())


def test_kv_read_batches_keep_objects_addresses_and_failure_statuses_aligned():
    class Store:
        def __init__(self):
            self.calls = []

        def batch_get_into_multi_buffers(self, keys, pointers, sizes):
            self.calls.append((keys, pointers, sizes))
            return [int(key) if key != "2" else -7 for key in keys]

    raw = Store()
    shared = MooncakeStoreService(raw)
    service = connector_module._KVReadService(shared, max_bytes=10)
    keys = [str(i) for i in range(5)]
    pointers = [[100 + i, 200 + i] for i in range(5)]
    sizes = [[3, 3], [2, 2], [4, 4], [7, 8], [0, 1]]
    assert service.get(keys, pointers, sizes) == [0, 1, -7, 3, 4]
    assert [call[0] for call in raw.calls] == [["0", "1"], ["2"], ["3"], ["4"]]
    assert [row for call in raw.calls for row in call[1]] == pointers
    assert [row for call in raw.calls for row in call[2]] == sizes
    assert service.load_queue is shared.load_queue


def test_kv_read_short_result_fails_only_its_batch():
    raw = SimpleNamespace(batch_get_into_multi_buffers=lambda keys, pointers, sizes: [0])
    service = connector_module._KVReadService(MooncakeStoreService(raw), max_bytes=10)
    assert service.get(["a", "b", "c"], [[1], [2], [3]], [[8], [3], [5]]) == [0, -1, -1]


def test_kv_batching_wraps_only_native_receivers(monkeypatch):
    shared = MooncakeStoreService(object())
    worker = JointStoreWorker.__new__(JointStoreWorker)
    worker.store_service = shared
    worker.kv_recv_threads = []
    worker.kv_send_thread = SimpleNamespace(store_service=shared)

    def register(owner, caches):
        owner.kv_recv_threads = [SimpleNamespace(store_service=owner.store_service) for _ in range(2)]

    monkeypatch.setattr(MooncakeStoreWorker, "register_kv_caches", register)
    worker.register_kv_caches({})
    assert worker.store_service is shared
    assert worker.kv_send_thread.store_service is shared
    receivers = [receiver.store_service for receiver in worker.kv_recv_threads]
    assert all(isinstance(service, connector_module._KVReadService) for service in receivers)
    assert all(service._service is shared for service in receivers)


@pytest.mark.parametrize("local_tokens", [0, 4, 12])
def test_parallel_hs_read_assembles_exact_rows_across_batches(connector, monkeypatch, local_tokens):
    attempt = install_attempt(connector, prompt_len=21)
    attempt.hashes = [bytes([i]) for i in range(5)]
    attempt.local_tokens = local_tokens
    save_prefix(connector, attempt, 5)
    monkeypatch.setattr(connector_module, "_READ_BATCH_BYTES", 2 * connector.block_size * connector._row_bytes)
    actual = connector._read_hs_blocks(attempt, 20)
    expected = captures(local_tokens, 20)
    for name, tensor in expected.items():
        torch.testing.assert_close(actual[name], tensor, rtol=0, atol=0)
    assert sum(connector.connector_worker.store.batch_reads) == 2 * ((20 - local_tokens) // 4)


@pytest.mark.parametrize(
    ("blocks", "blocks_per_batch", "pools"),
    [(1, 4, []), (2, 4, [2]), (2, 1, [1]), (3, 2, [1, 2])],
    ids=["one-block", "one-batch", "single-block-batches", "mixed-batches"],
)
def test_hs_read_starts_only_pools_with_work_to_overlap(connector, monkeypatch, blocks, blocks_per_batch, pools):
    attempt = install_attempt(connector, prompt_len=13)
    save_prefix(connector, attempt, blocks)
    batch_bytes = blocks_per_batch * connector.block_size * connector._row_bytes
    monkeypatch.setattr(connector_module, "_READ_BATCH_BYTES", batch_bytes)
    started = []

    def executor_factory(**kwargs):
        started.append(kwargs["max_workers"])
        return ThreadPoolExecutor(**kwargs)

    monkeypatch.setattr(connector_module, "ThreadPoolExecutor", executor_factory)
    actual = connector._read_hs_blocks(attempt, 4 * blocks)
    assert started == pools
    for name, expected in captures(0, 4 * blocks).items():
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["decode", "submit_before_queue", "submit_after_queue"])
def test_hs_failure_waits_for_a_cpu_sibling(connector, monkeypatch, failure):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    entered = threading.Event()
    sibling_entered = threading.Event()
    first_finished = threading.Event()
    failed = threading.Event()
    release_first = threading.Event()
    release = threading.Event()
    decode = connector_module.decode_hs

    def blocked_decode(payload, spec):
        if failure == "decode" and spec.start == 0:
            assert sibling_entered.wait(timeout=5)
            failed.set()
            raise ValueError("injected decoder failure")
        if spec.start == 0:
            entered.set()
            assert release_first.wait(timeout=5)
        else:
            sibling_entered.set()
            assert release.wait(timeout=5)
        result = decode(payload, spec)
        if spec.start == 0:
            first_finished.set()
        return result

    monkeypatch.setattr(connector_module, "decode_hs", blocked_decode)
    if failure.startswith("submit"):

        def executor_factory(**kwargs):
            executor = ThreadPoolExecutor(**kwargs)
            if kwargs.get("max_workers") != 2:
                return executor
            submit = executor.submit
            submissions = 0

            def fail_second_submission(*args, **fields):
                nonlocal submissions
                submissions += 1
                if submissions == 2:
                    assert entered.wait(timeout=5)
                    if failure == "submit_after_queue":
                        submit(*args, **fields)
                        assert sibling_entered.wait(timeout=5)
                    failed.set()
                    raise RuntimeError("injected submission failure")
                return submit(*args, **fields)

            monkeypatch.setattr(executor, "submit", fail_second_submission)
            return executor

        monkeypatch.setattr(connector_module, "ThreadPoolExecutor", executor_factory)
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(connector._read_hs_blocks, attempt, 8)
        try:
            assert failed.wait(timeout=5)
            if failure == "submit_after_queue":
                release_first.set()
                assert first_finished.wait(timeout=5)

            with pytest.raises(TimeoutError):
                future.result(timeout=0.2)
        finally:
            release_first.set()
            release.set()
        expected_error = ValueError if failure == "decode" else RuntimeError
        with pytest.raises(expected_error, match="injected"):
            future.result(timeout=5)


def test_hs_prefetch_reads_only_one_batch_ahead_while_decoding(connector, monkeypatch):
    attempt = install_attempt(connector, prompt_len=13)
    save_prefix(connector, attempt, 3)
    monkeypatch.setattr(connector_module, "_READ_BATCH_BYTES", connector.block_size * connector._row_bytes)
    store = connector.connector_worker.store
    get = store.get_batch
    decode = connector_module.decode_hs
    next_fetched = threading.Event()
    decoding = threading.Event()
    release = threading.Event()

    def fetch(keys):
        result = get(keys)
        if len(store.batch_reads) == 2:
            next_fetched.set()
        return result

    def held_decode(payload, spec):
        if spec.start == 0:
            decoding.set()
            assert release.wait(timeout=5)
        return decode(payload, spec)

    monkeypatch.setattr(store, "get_batch", fetch)
    monkeypatch.setattr(connector_module, "decode_hs", held_decode)
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(connector._read_hs_blocks, attempt, 12)
        try:
            assert decoding.wait(timeout=5)
            assert next_fetched.wait(timeout=5), "next Store read did not overlap the held decoder"
            assert len(store.batch_reads) == 2, "read ahead exceeded one batch"
            assert not future.done()
        finally:
            release.set()
        actual = future.result(timeout=5)
    for name, expected in captures(0, 12).items():
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)


def test_hs_validation_failure_drains_outstanding_prefetch(connector, monkeypatch):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    monkeypatch.setattr(connector_module, "_READ_BATCH_BYTES", connector.block_size * connector._row_bytes)
    store = connector.connector_worker.store
    get = store.get_batch
    decode = connector_module.decode_hs
    next_read = threading.Event()
    failed = threading.Event()
    release = threading.Event()
    reads = 0

    def held_fetch(keys):
        nonlocal reads
        reads += 1
        if reads == 2:
            next_read.set()
            assert release.wait(timeout=5)
        return get(keys)

    def failed_decode(payload, spec):
        if spec.start == 0:
            assert next_read.wait(timeout=5)
            failed.set()
            raise ValueError("injected HS validation failure")
        return decode(payload, spec)

    monkeypatch.setattr(store, "get_batch", held_fetch)
    monkeypatch.setattr(connector_module, "decode_hs", failed_decode)
    with ThreadPoolExecutor(max_workers=1) as reader:
        future = reader.submit(connector._read_hs_blocks, attempt, 8)
        try:
            assert failed.wait(timeout=5)
            with pytest.raises(TimeoutError):
                future.result(timeout=0.2)
        finally:
            release.set()
        with pytest.raises(ValueError, match="injected HS validation"):
            future.result(timeout=5)


def test_failed_prefetch_discards_every_restored_row(connector, monkeypatch):
    attempt = install_attempt(connector)
    save_prefix(connector, attempt, 2)
    monkeypatch.setattr(connector_module, "_READ_BATCH_BYTES", connector.block_size * connector._row_bytes)
    store = connector.connector_worker.store
    get = store.get_batch
    reads = 0

    def fail_second_fetch(keys):
        nonlocal reads
        reads += 1
        if reads == 2:
            raise RuntimeError("injected HS prefetch failure")
        return get(keys)

    monkeypatch.setattr(store, "get_batch", fail_second_fetch)
    begin_read(connector, attempt)
    connector.native_result = KVConnectorTransferResults(finished_recving={attempt.token})
    connector._read_executor.run()
    result = connector.get_transfer_results(set())
    assert result.failed_recving == {attempt.req_id}
    assert result.finished_recving == {attempt.req_id}
    assert attempt.rows is None
    assert attempt.external_tokens == 0
    assert connector._reserved_bytes == 0
