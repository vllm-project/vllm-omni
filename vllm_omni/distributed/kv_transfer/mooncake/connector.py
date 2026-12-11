# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bulk KV/HS loading for Qwen3-Omni turn and duplex serving on MRv2.

The native Mooncake connector owns KV copies and their GPU block references.
This adapter adds a joint lookup on its worker, request-attempt identities,
bounded CPU capture storage, and delayed receive completion.

The adapter reports its work through the native per-operation telemetry, next
to the native ``lookup_exists``, ``load_get``, ``save_exists`` and ``save_put``:

================  ========================================================
Operation         One record per
================  ========================================================
``lookup_wait``   Prefix lookup, as the scheduler waited for it.
``joint_lookup``  Prefix lookup. Keys are the blocks that have KV; failed
                  keys are those the request cannot reuse.
``joint_load``    Load attempt, from submission to its outcome. Keys are
                  blocks; the status is ``ok`` or why the load did not
                  restore them.
``hs_get``        HS prefix read and validation.
``hs_put``        Save job's HS object writes; ``skipped`` when the save
                  queue or staging budget is full, or when an earlier save
                  of the same request attempt failed.
``hs_commit``     Save job's completion records. Failed keys are blocks
                  left unpublished: their KV never appeared or a record
                  write failed.
================  ========================================================
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import MooncakeStoreConnector
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    LoadSpec,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import MooncakeStoreConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import MooncakeStoreScheduler
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import MooncakeStoreWorker
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from vllm_omni.config.model import load_outer_hf_config

from .config import MooncakeConfig
from .thinker_captures import CaptureTensors, HSBlockSpec, RequestHS, decode_hs, encode_hs, hs_key, prefix_digest

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from vllm_omni.config.model import OmniModelConfig

logger = init_logger(__name__)
_INIT_LOCK = threading.Lock()
_HS_HEADER_ALLOWANCE = 16392
# One Store round trip fetches the HS objects and completion records of up to
# this many payload bytes, far below the client's default 4 GiB buffer.
_READ_BATCH_BYTES = 16 * 1024 * 1024

_KV_READ_BATCH_BYTES = 96 * 1024 * 1024
_KV_POLL_SECONDS = 0.005
# The load path and library version do not change cached values;
# model_revision identifies the weights.
_UNSTABLE_CONFIG_KEYS = frozenset({"_name_or_path", "transformers_version"})
# vLLM 0.35 serves a Qwen3-Omni checkpoint with only its Thinker config.
_QWEN3_OMNI_THINKER_TYPES = frozenset({"qwen3_omni_moe", "qwen3_omni_moe_thinker"})


def _stable_config(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _stable_config(item) for key, item in value.items() if key not in _UNSTABLE_CONFIG_KEYS}
    if isinstance(value, list):
        return [_stable_config(item) for item in value]
    return value


def cache_namespace(
    settings: MooncakeConfig,
    hf_config: PretrainedConfig,
    hidden_layer: int,
    dtype: torch.dtype,
    kv_spec: AttentionSpec,
    kv_cache_layout: str,
) -> str:
    """Digest every setting that can change stored KV or HS values."""
    identity = {
        "namespace": settings.namespace,
        "revision": settings.model_revision,
        "stage": "thinker",
        "format": 1,
        "layer": hidden_layer,
        "config": _stable_config(hf_config.to_dict()),
        "dtype": str(dtype),
        "kv_spec": repr(kv_spec),
        "kv_cache_layout": kv_cache_layout,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()


def _checkpoint_config(model: OmniModelConfig) -> PretrainedConfig:
    """Return the full Qwen3-Omni config, which names the Talker's input layer.

    The served config can hold only the Thinker; this follows the model's lookup.
    """
    config = getattr(model, "_qwen3_omni_handoff_config", None)
    if config is None:
        config = model.hf_config
        if not hasattr(config, "thinker_config"):
            config = load_outer_hf_config(model)
    return config


def _lookup_queue_drained() -> None:
    """Marker job: it runs only after every lookup queued before it has finished."""


class JointStoreScheduler(MooncakeStoreScheduler):
    """Skip native save jobs when the request computed no new whole block."""

    def __init__(self, config: VllmConfig, kv_config: KVCacheConfig) -> None:
        self.reused_tokens: dict[str, int] = {}
        super().__init__(config, kv_config)

    def _reference_save_blocks(self, requests: list[ReqMeta]) -> None:
        for req in requests:
            reused = self.reused_tokens.get(req.req_id, 0)
            if req.can_save and reused:
                start = max(req.token_ids_start, reused)
                if req.token_ids is not None:
                    req.token_ids = req.token_ids[start - req.token_ids_start :]
                req.token_ids_start = start
                if req.token_len_chunk <= reused:
                    req.can_save = False
        super()._reference_save_blocks(requests)


class _KVReadService:
    """Keep whole KV objects within a byte target on the receivers' Store service.

    The pinned Store waits for each batch before returning. The native receiver
    retains the destination block references until this complete call returns.
    Lookups and saves keep the shared service and its behavior.
    """

    def __init__(self, service: Any, max_bytes: int = _KV_READ_BATCH_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError("KV read batch target must be positive")
        self._service = service
        self._max_bytes = max_bytes

    def __getattr__(self, name: str) -> Any:
        return getattr(self._service, name)

    def get(self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]) -> list[int]:
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("KV read keys, pointers, and sizes must align")
        # The native service checks each batch's result count, so a short
        # result fails only the keys of its own batch.
        result: list[int] = []
        first, used = 0, 0
        for index, parts in enumerate(sizes):
            nbytes = sum(parts)
            if index > first and used + nbytes > self._max_bytes:
                result.extend(self._service.get(keys[first:index], addrs[first:index], sizes[first:index]))
                first, used = index, 0
            used += nbytes
        if first < len(keys):
            result.extend(self._service.get(keys[first:], addrs[first:], sizes[first:]))
        return result


class JointStoreWorker(MooncakeStoreWorker):
    """Use the existing lookup RPC to return joint, contiguous availability."""

    def __init__(self, config: VllmConfig, kv_config: KVCacheConfig, namespace: str, max_tokens: int) -> None:
        self.hs_namespace = namespace
        self.max_hs_tokens = max_tokens
        super().__init__(config, kv_config)
        if self.block_size != self.hash_block_size:
            raise ValueError("Mooncake KV/HS currently requires equal KV and hash block sizes")

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        super().register_kv_caches(kv_caches)

        for receiver in self.kv_recv_threads:
            if not isinstance(receiver.store_service, _KVReadService):
                receiver.store_service = _KVReadService(receiver.store_service)

    def wait_for_save(self, metadata: MooncakeStoreConnectorMetadata) -> None:
        if self.kv_send_thread is not None:
            with self.kv_send_thread.done_task_lock:
                for req in metadata.requests:
                    if req.can_save:
                        self.kv_send_thread._saved_offset.setdefault(req.req_id, req.token_ids_start)
        super().wait_for_save(metadata)

    def _record_lookup(self, started: float, found: int, matched: int, status: str | None = None) -> None:
        """Report the blocks that have KV and how many of them lack usable HS."""
        self._record_kv_connector_operation(
            "joint_lookup",
            time.perf_counter() - started,
            found,
            status=status or ("ok" if matched == found else "partial_failure"),
            num_failed_keys=found - matched,
        )

    def lookup(self, num_tokens: int, block_hashes: Sequence[BlockHash]) -> MooncakeLookupResult | None:
        result = super().lookup(num_tokens, block_hashes)
        if result is None:
            # The native lookup failed and recorded it; the server reports an
            # error reply, which the client counts as a failure and a miss.
            return None
        started = time.perf_counter()
        found = result.hit_length // self.block_size
        end = min(result.hit_length, self.max_hs_tokens)
        end -= end % self.block_size
        hashes = block_hashes[: end // self.block_size]
        keys: list[str] = []
        for block_hash in hashes:
            key = hs_key(self.hs_namespace, block_hash)
            keys.extend((key, key + ":ready"))
        if not keys:
            self._record_lookup(started, found, 0)
            return MooncakeLookupResult(0)
        try:
            exists = self.store.batch_is_exist(keys)
        except (RuntimeError, OSError) as exc:
            logger.warning("Mooncake HS lookup failed: %s", exc)
            self._record_lookup(started, found, 0, "error")
            return MooncakeLookupResult(0)
        matched = 0
        for index in range(len(hashes)):
            pair = exists[2 * index : 2 * index + 2]
            if len(pair) != 2 or not all(value == 1 for value in pair):
                break
            matched += self.block_size
        self._record_lookup(started, found, matched // self.block_size)
        return MooncakeLookupResult(
            matched,
            tuple(replace(boundary, num_tokens=matched) for boundary in result.tail_key_boundaries) if matched else (),
        )


@dataclass
class Attempt:
    """An engine request ID plus a unique retry/preemption generation.

    Ordinary serving already assigns unique internal IDs when a client reuses
    an external ID. Native completion messages must keep that engine identity;
    ``token`` additionally fences successive loads within one engine request.
    """

    req_id: str
    token: str
    prompt_len: int
    hashes: list[bytes] = field(default_factory=list)
    rows: RequestHS | None = None
    cancelled: bool = False
    local_tokens: int = 0
    external_tokens: int = 0
    recomputed_tokens: int = 0
    hits_reported: bool = False


@dataclass
class PendingRead:
    attempt: Attempt
    reserved_bytes: int
    deadline: float
    future: Future[dict[str, torch.Tensor]] | None = None
    kv_done: bool = False
    failed: bool = False
    failure_reported: bool = False
    completion_reported: bool = False
    block_ids: frozenset[int] = frozenset()
    ordered_block_ids: tuple[int, ...] = ()
    started: float = field(default_factory=time.perf_counter)
    # Why the load failed, reported as the ``joint_load`` status.
    reason: str = ""

    def fail(self, reason: str) -> None:
        self.failed = True
        self.reason = self.reason or reason


@dataclass
class PendingSave:
    """Complete prompt blocks queued for saving, with their staging budget."""

    attempt: Attempt
    blocks: list[tuple[int, int, CaptureTensors]]
    reserved_bytes: int


class JointMetadata(MooncakeStoreConnectorMetadata):
    """Native KV transfer metadata plus Omni request-attempt ownership."""

    def __init__(
        self,
        native: MooncakeStoreConnectorMetadata,
        attempts: dict[str, str],
        finished: set[str],
        cancelled: set[str],
        local_tokens: dict[str, int] | None = None,
    ) -> None:
        super().__init__(native.unfinished_request_ids, native.preempted_req_ids)
        self.requests = native.requests
        self.omni_attempts = attempts
        self.omni_finished = finished
        self.omni_cancelled = cancelled
        self.omni_local_tokens = local_tokens or {}


class OmniMooncakeStoreConnector(MooncakeStoreConnector):
    """Opt-in TP=1 full-attention adapter. All reads precede computation."""

    def __init__(
        self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig | None = None
    ) -> None:
        self._closed = False
        self._lock = threading.RLock()
        self._read_executor: ThreadPoolExecutor | None = None
        self._save_executor: ThreadPoolExecutor | None = None
        self._attempts: dict[str, Attempt] = {}
        self._delivered_until: dict[str, int] = {}
        self._reads: dict[str, PendingRead] = {}
        self._saves: dict[Future[bool], PendingSave] = {}
        self._reserved_bytes = 0
        self._scheduler_attempts: dict[str, str] = {}
        self._local_tokens: dict[str, int] = {}
        self.local_prefix_caching = bool(vllm_config.cache_config.enable_prefix_caching)
        self._prefix_cache_promoter: Callable[[list[int], CaptureTensors], None] | None = None
        self._lookup_started: dict[str, float] = {}
        self._lookup_stats = MooncakeStoreConnectorStats()
        self._lookup_probe: Future[None] | None = None
        self._bypass: set[str] = set()
        self._retired: set[str] = set()
        self._cancelled: set[str] = set()
        self.connector_worker = None
        self.connector_scheduler: JointStoreScheduler | None = None
        self.settings = MooncakeConfig.from_vllm_config(vllm_config)
        self._validate_supported(vllm_config, kv_cache_config)
        assert kv_cache_config is not None
        assert kv_cache_config.kv_cache_layout is not None
        assert vllm_config.kv_transfer_config is not None
        model = vllm_config.model_config
        self.hidden_layer = _checkpoint_config(model).talker_config.accept_hidden_layer
        self.hidden_size = model.hf_text_config.hidden_size
        self.hs_dtype = model.dtype
        spec = next(iter(kv_cache_config.kv_cache_groups[0].kv_cache_specs.values()))
        self.block_size = spec.block_size
        self._row_bytes = 2 * self.hidden_size * torch.empty((), dtype=self.hs_dtype).element_size()
        self.namespace = cache_namespace(
            self.settings, model.hf_config, self.hidden_layer, self.hs_dtype, spec, kv_cache_config.kv_cache_layout
        )
        # Isolate native KV as well as HS across incompatible checkpoints.
        # Asynchronous lookup keeps a slow Store off the scheduling path.
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        extra.update(cache_prefix=self.namespace, load_async=True, lookup_async=True, save_decode_cache=False)
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self._capacity_only = False
        self._kv_cache_config = kv_cache_config
        self._kv_cache_events = None
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = JointStoreScheduler(vllm_config, kv_cache_config)
            self._require_ordered_async_lookup(self.connector_scheduler)
        else:
            # The pinned upstream constructor reads a process environment
            # variable. Keep this scoped to construction and restore it.
            with _INIT_LOCK:
                previous = os.environ.get("MOONCAKE_CONFIG_PATH")
                os.environ["MOONCAKE_CONFIG_PATH"] = self.settings.config_file
                try:
                    self.connector_worker = JointStoreWorker(
                        vllm_config,
                        kv_cache_config,
                        self.namespace,
                        self.settings.max_hs_bytes // (3 * self._row_bytes),
                    )
                finally:
                    if previous is None:
                        os.environ.pop("MOONCAKE_CONFIG_PATH", None)
                    else:
                        os.environ["MOONCAKE_CONFIG_PATH"] = previous
            # Loads have running deadlines; a save waiting for its native KV
            # object must never hold the worker a load needs.
            self._read_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="omni-mooncake-hs-read")
            self._save_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="omni-mooncake-hs-save")

    @staticmethod
    def _require_ordered_async_lookup(scheduler: MooncakeStoreScheduler) -> None:
        """Fail at startup if the pinned lookup client contract has changed.

        The stall guard queues a marker job behind pending lookups and treats
        its completion as proof that they have ended. That holds only while
        the client runs lookups one at a time, in submission order.
        """
        client = scheduler.client
        executor = getattr(client, "executor", None)
        if (
            scheduler.lookup_async is not True
            or not isinstance(executor, ThreadPoolExecutor)
            or executor._max_workers != 1
            or not isinstance(getattr(client, "_lookups", None), dict)
            or not callable(getattr(client, "discard", None))
        ):
            raise ValueError(
                "Mooncake KV/HS requires the pinned vLLM lookup client, which runs "
                "asynchronous lookups one at a time; recheck the lookup stall guard "
                "before upgrading vLLM"
            )

    @staticmethod
    def _validate_supported(config: VllmConfig, kv_config: KVCacheConfig | None) -> None:
        model = cast("OmniModelConfig", config.model_config)
        parallel = config.parallel_config
        if not current_platform.is_cuda():
            raise ValueError("Mooncake KV/HS requires CUDA")
        if any(
            size != 1
            for size in (
                parallel.tensor_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.data_parallel_size,
                parallel.decode_context_parallel_size,
                parallel.prefill_context_parallel_size,
            )
        ):
            raise ValueError("Mooncake KV/HS requires a single TP=1 serving replica")
        if (
            getattr(model, "model_stage", None) != "thinker"
            or model.hf_config.model_type not in _QWEN3_OMNI_THINKER_TYPES
        ):
            raise ValueError("Mooncake KV/HS supports the Qwen3-Omni Thinker only")
        if model.quantization is not None or config.quant_config is not None:
            raise ValueError("Mooncake KV/HS does not yet support a quantized Thinker")
        if config.speculative_config or config.lora_config:
            raise ValueError("Mooncake KV/HS does not support speculation or LoRA")
        multimodal = getattr(model, "multimodal_config", None)
        if (
            multimodal is not None
            and multimodal.mm_processor_cache_gb == 0
            and not config.cache_config.enable_prefix_caching
        ):
            # With this cache and local prefix caching both off, vLLM names
            # media by a per-process request counter, not by content. Those
            # names repeat after a restart, so a Store that outlives the
            # server could return another request's audio or image prefix.
            raise ValueError(
                "Mooncake KV/HS requires content-hashed multimodal inputs; set mm_processor_cache_gb above 0"
            )
        transfer = config.kv_transfer_config
        if transfer is None or transfer.kv_load_failure_policy != "recompute":
            raise ValueError("Mooncake KV/HS requires kv_load_failure_policy='recompute'")
        if transfer.kv_role != "kv_both":
            raise ValueError("Mooncake KV/HS requires kv_role='kv_both'")
        if getattr(model, "engine_output_type", "text") == "text":
            raise ValueError("Mooncake KV/HS requires Thinker capture outputs for Talker")
        if kv_config is None or len(kv_config.kv_cache_groups) != 1:
            raise ValueError("Mooncake KV/HS requires one full-attention KV group")
        # Upstream #61452: the group's spec(s) live in ``kv_cache_specs`` and the
        # allocation policy in ``manager_config``. "Ordinary full attention" is a
        # FullAttentionManager group whose specs are exactly AttentionSpec —
        # excluding MLA (attention but not ordinary) and omni's chunk-window
        # spec (a different AttentionSpec subclass).
        group = kv_config.kv_cache_groups[0]
        if group.manager_config.manager_cls is not FullAttentionManager or any(
            type(spec) is not AttentionSpec for spec in group.kv_cache_specs.values()
        ):
            raise ValueError("Mooncake KV/HS requires ordinary full attention")
        if kv_config.kv_cache_layout is None:
            raise ValueError("Mooncake KV/HS requires a resolved physical KV cache layout")

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        assert self.connector_scheduler is not None
        req_id = request.request_id
        previous = self._local_tokens.get(req_id)
        if previous is not None and previous != num_computed_tokens:
            self._end_lookup(req_id)
        self._local_tokens[req_id] = num_computed_tokens
        if self.local_prefix_caching:
            self.connector_scheduler.reused_tokens[req_id] = num_computed_tokens
        local_limit = (request.num_prompt_tokens - 1) // self.block_size * self.block_size
        if num_computed_tokens > 0 and num_computed_tokens >= local_limit:
            self._end_lookup(req_id)
            return 0, False
        if req_id in self._bypass or self._lookup_stalled():
            if req_id not in self._bypass:
                self._lookup_stats.record_operation("lookup_wait", 0.0, 1, status="skipped", num_failed_keys=1)
            self._end_lookup(req_id)
            return 0, False
        started = self._lookup_started.setdefault(req_id, time.monotonic())
        if num_computed_tokens:
            result = self.connector_scheduler.client.lookup(
                req_id,
                request.num_tokens - num_computed_tokens,
                request.block_hashes[num_computed_tokens // self.block_size :],
                non_block=True,
            )
            matched, load_async = (None, False) if result is None else (result.hit_length, bool(result.hit_length))
            if result is not None and result.hit_length:
                self.connector_scheduler.load_specs[req_id] = LoadSpec(
                    num_computed_tokens,
                    num_computed_tokens + result.hit_length,
                    False,
                    tail_key_boundaries=tuple(
                        replace(boundary, num_tokens=boundary.num_tokens + num_computed_tokens)
                        for boundary in result.tail_key_boundaries
                    ),
                )
        else:
            matched, load_async = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if matched is not None:
            self._lookup_started.pop(req_id, None)
            self._lookup_stats.record_operation("lookup_wait", time.monotonic() - started, 1)
            matched, load_async = self._cap_at_prompt(request, num_computed_tokens, matched, load_async)
            if self.local_prefix_caching:
                self.connector_scheduler.reused_tokens[req_id] = num_computed_tokens + matched
            return matched, load_async
        if time.monotonic() - started < self.settings.load_timeout_seconds:
            return None, False
        self._lookup_stats.record_operation(
            "lookup_wait", time.monotonic() - started, 1, status="timeout", num_failed_keys=1
        )
        logger.warning(
            "Mooncake prefix lookup for %s exceeded %.1f s; computing the request without the cache",
            req_id,
            self.settings.load_timeout_seconds,
        )
        # The pinned client sends lookups one at a time over one socket, so a
        # stalled reply delays every later lookup. Treat new requests as
        # misses until the work queued before this marker has finished.
        self._lookup_probe = self.connector_scheduler.client.executor.submit(_lookup_queue_drained)
        self._bypass.add(req_id)
        self._end_lookup(req_id)
        return 0, False

    def _lookup_stalled(self) -> bool:
        if self._lookup_probe is not None and self._lookup_probe.done():
            self._lookup_probe = None
        return self._lookup_probe is not None

    def _end_lookup(self, req_id: str) -> None:
        assert self.connector_scheduler is not None
        # Cancels a queued lookup; a running one finishes unobserved.
        self.connector_scheduler.client.discard(req_id)
        self.connector_scheduler.load_specs.pop(req_id, None)
        self._lookup_started.pop(req_id, None)

    def _cap_at_prompt(
        self, request: Request, num_computed_tokens: int, matched: int, load_async: bool
    ) -> tuple[int, bool]:
        """Keep an admitted hit within the prompt blocks whose HS can be restored.

        A preempted request resumes with its generated tokens, and the pinned
        lookup covers those too, so a longer stored prefix can match past the
        prompt. Those positions are recomputed instead.
        """
        assert self.connector_scheduler is not None
        spec = self.connector_scheduler.load_specs.get(request.request_id)
        limit = request.num_prompt_tokens - int(self.local_prefix_caching)
        limit -= limit % self.block_size
        if spec is None or spec.kvpool_cached_tokens <= limit:
            return matched, load_async
        if limit <= num_computed_tokens:
            del self.connector_scheduler.load_specs[request.request_id]
            return 0, False
        spec.kvpool_cached_tokens = limit
        spec.tail_key_boundaries = tuple(replace(boundary, num_tokens=limit) for boundary in spec.tail_key_boundaries)
        return limit - num_computed_tokens, load_async

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if self.connector_worker is not None:
            return super().get_kv_connector_stats()
        # The scheduler role has no native telemetry; it reports lookup waits.
        if self._lookup_stats.is_empty():
            return None
        stats, self._lookup_stats = self._lookup_stats, MooncakeStoreConnectorStats()
        return stats

    def _record(
        self, operation: str, started: float, keys: int, *, nbytes: int = 0, status: str = "ok", failed: int = 0
    ) -> None:
        """Report one worker operation through the native Mooncake telemetry."""
        assert self.connector_worker is not None
        self.connector_worker._record_kv_connector_operation(
            operation,
            time.perf_counter() - started,
            keys,
            num_bytes=nbytes,
            status=status,
            num_failed_keys=failed,
        )

    def reset_cache(self) -> bool | None:
        if self.role != KVConnectorRole.SCHEDULER:
            return None
        # The pinned reset drains native KV writes and then removes every
        # object in the Store. HS writes are outside that barrier, so an old
        # save could repopulate the cache, and other namespaces would be lost.
        logger.warning("Mooncake KV/HS does not support online connector reset; use a new namespace instead")
        return False

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        super().update_connector_output(connector_output)
        assert self.connector_scheduler is not None
        reused = self.connector_scheduler.reused_tokens
        for req_id in connector_output.failed_recving or ():
            self._bypass.add(req_id)
            if self.local_prefix_caching and req_id in reused:
                # A failed load is not looked up again. If recovery keeps
                # the local prefix, only that prefix remains reused; save the
                # recomputed suffix.
                reused[req_id] = self._local_tokens.get(req_id, 0)
        for req_id in connector_output.finished_recving or ():
            if req_id not in self._bypass:
                continue
            # Rotate only after native copies drain and recovery can run.
            self._scheduler_attempts.pop(req_id, None)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        if request.status in (RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_ERROR):
            self._cancelled.add(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> JointMetadata:
        assert self.connector_scheduler is not None
        retired = set(scheduler_output.finished_req_ids) | set(scheduler_output.preempted_req_ids or ())
        for req_id in retired:
            self._scheduler_attempts.pop(req_id, None)
            self._local_tokens.pop(req_id, None)
            if self.local_prefix_caching:
                self.connector_scheduler.reused_tokens.pop(req_id, None)
            self._lookup_started.pop(req_id, None)
            self._bypass.discard(req_id)
        native = cast(MooncakeStoreConnectorMetadata, super().build_connector_meta(scheduler_output))
        req_ids = {req.req_id for req in native.requests} | set(scheduler_output.num_scheduled_tokens)
        for req_id in req_ids:
            if req_id not in self._scheduler_attempts:
                self._scheduler_attempts[req_id] = uuid.uuid4().hex
        metadata = JointMetadata(
            native,
            dict(self._scheduler_attempts),
            set(scheduler_output.finished_req_ids),
            set(self._cancelled) | set(scheduler_output.preempted_req_ids or ()),
            {req_id: self._local_tokens.get(req_id, 0) for req_id in req_ids},
        )
        self._cancelled.clear()
        return metadata

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        # Bind before the forward: native async load submission itself may be
        # deferred until post_forward, after the runner snapshots the attempt.
        connector_metadata = cast(JointMetadata, connector_metadata)
        metadata = copy(connector_metadata)
        with self._lock:
            cancelled_tokens = set()
            for req_id in connector_metadata.omni_finished:
                self._delivered_until.pop(req_id, None)
            for req_id in connector_metadata.omni_finished | connector_metadata.preempted_req_ids:
                old = self._attempts.pop(req_id, None)
                if old:
                    # A normal response may finish before its best-effort
                    # save drains. Only abort/preemption invalidates writes.
                    old.cancelled = req_id in connector_metadata.omni_cancelled
                    old.rows = None
                    self._retired.add(old.token)
                    if old.cancelled:
                        cancelled_tokens.add(old.token)
            for req_id, token in connector_metadata.omni_attempts.items():
                old = self._attempts.get(req_id)
                if old is not None and old.token != token:
                    old.cancelled = True
                    old.rows = None
                    self._retired.add(old.token)
                    cancelled_tokens.add(old.token)
                if old is None or old.token != token:
                    self._attempts[req_id] = Attempt(
                        req_id, token, 0, local_tokens=connector_metadata.omni_local_tokens.get(req_id, 0)
                    )
            metadata.requests = []
            for req in connector_metadata.requests:
                attempt = self._attempts[req.req_id]
                attempt.prompt_len = req.num_prompt_tokens
                attempt.hashes = list(req.block_hashes)
                if req.load_spec is not None and req.load_spec.can_load:
                    attempt.local_tokens = req.load_spec.vllm_cached_tokens
                native = copy(req)
                native.req_id = attempt.token
                metadata.requests.append(native)
            # Native preemption immediately invalidates queued store jobs.
            # Normal finishes instead retire through get_transfer_results,
            # which preserves their ledger until all pinned jobs drain.
            metadata.preempted_req_ids = cancelled_tokens
            metadata.unfinished_request_ids = {a.token for a in self._attempts.values()}
        super().bind_connector_metadata(metadata)

    def set_prefix_cache_promoter(self, promote: Callable[[list[int], CaptureTensors], None]) -> None:
        """Install matching pool rows before loaded KV becomes locally reusable."""
        self._prefix_cache_promoter = promote

    def request_cache_stats(self, req_id: str) -> dict[str, int]:
        """Request-attempt counters; external counts reflect successful loads."""
        with self._lock:
            attempt = self._attempts[req_id]
            return {
                "local_tokens": attempt.local_tokens,
                "external_tokens": attempt.external_tokens,
                "recomputed_tokens": attempt.recomputed_tokens,
            }

    def current_attempt(self, req_id: str) -> str | None:
        with self._lock:
            attempt = self._attempts.get(req_id)
            return attempt.token if attempt is not None and not attempt.cancelled else None

    def _spec(self, block_hash: bytes, index: int) -> HSBlockSpec:
        return HSBlockSpec(
            self.namespace,
            prefix_digest(block_hash),
            index * self.block_size,
            (index + 1) * self.block_size,
            self.hidden_layer,
            self.hidden_size,
            self.hs_dtype,
        )

    def _read_hs(self, attempt: Attempt, tokens: int) -> dict[str, torch.Tensor]:
        """Read and validate one prefix, reported as a single ``hs_get``."""
        started = time.perf_counter()
        restored_tokens = tokens - attempt.local_tokens
        keys = 2 * (restored_tokens // self.block_size)
        try:
            tensors = self._read_hs_blocks(attempt, tokens)
        except (ValueError, RuntimeError, OSError):
            if attempt.cancelled:
                self._record("hs_get", started, keys, status="cancelled")
            else:
                self._record("hs_get", started, keys, status="error", failed=keys)
            raise
        self._record("hs_get", started, keys, nbytes=restored_tokens * self._row_bytes)
        return tensors

    def _copy_hs_blocks(
        self,
        attempt: Attempt,
        values: list[bytes],
        hashes: list[bytes],
        first_block: int,
        outputs: CaptureTensors,
        start_row: int,
    ) -> None:
        """Validate and copy one disjoint CPU row range; publish nothing."""
        row = start_row
        for index, block_hash in enumerate(hashes):
            if attempt.cancelled:
                raise ValueError("cancelled HS load")
            payload, ready = values[2 * index : 2 * index + 2]
            if not isinstance(payload, bytes) or not payload:
                raise ValueError("missing HS object")
            if ready != hashlib.sha256(payload).digest():
                raise ValueError("HS object has no matching completion record")
            tensors = decode_hs(payload, self._spec(block_hash, first_block + index))
            end = row + self.block_size
            for name in ("embedding", "hidden"):
                outputs[name][row:end].copy_(tensors[name])
            row = end

    def _read_hs_blocks(self, attempt: Attempt, tokens: int) -> CaptureTensors:
        assert self.connector_worker is not None
        store = self.connector_worker.store
        if tokens > attempt.prompt_len:
            raise ValueError("HS prefix extends past the prompt")
        first_block = attempt.local_tokens // self.block_size
        hashes = attempt.hashes[first_block : tokens // self.block_size]
        n = tokens - attempt.local_tokens
        if not hashes or len(hashes) * self.block_size != n:
            raise ValueError("incomplete HS prefix")

        outputs = {
            name: torch.empty((n, self.hidden_size), dtype=self.hs_dtype, device="cpu")
            for name in ("embedding", "hidden")
        }
        per_batch = max(1, _READ_BATCH_BYTES // (self.block_size * self._row_bytes))

        def read_batch(first: int) -> list[bytes]:
            if attempt.cancelled:
                raise ValueError("cancelled HS load")
            batch = hashes[first : first + per_batch]
            keys = [hs_key(self.namespace, block_hash) for block_hash in batch]
            return store.get_batch([name for key in keys for name in (key, key + ":ready")])

        # Pools start only when there is work to overlap: a single batch is
        # read on this worker, and a single block is decoded here. Leaving the
        # stack still drains every started pool before the read returns.
        with ExitStack() as pools:
            reader: ThreadPoolExecutor | None = None
            decoder: ThreadPoolExecutor | None = None
            pending: Future[list[bytes]] | None = None
            if len(hashes) > per_batch:
                reader = pools.enter_context(
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="omni-mooncake-hs-prefetch")
                )
                pending = reader.submit(read_batch, 0)
            for first in range(0, len(hashes), per_batch):
                if attempt.cancelled:
                    raise ValueError("cancelled HS load")
                batch = hashes[first : first + per_batch]
                values = read_batch(first) if pending is None else pending.result()
                if len(values) != 2 * len(batch):
                    raise ValueError("HS batch read failed")
                next_first = first + per_batch
                if next_first < len(hashes):
                    assert reader is not None
                    pending = reader.submit(read_batch, next_first)
                if len(batch) == 1:
                    self._copy_hs_blocks(attempt, values, batch, first_block + first, outputs, first * self.block_size)
                    continue
                if decoder is None:
                    decoder = pools.enter_context(
                        ThreadPoolExecutor(max_workers=2, thread_name_prefix="omni-mooncake-hs-decode")
                    )
                group_size = (len(batch) + 1) // 2
                futures = []
                for offset in range(0, len(batch), group_size):
                    group = batch[offset : offset + group_size]
                    futures.append(
                        decoder.submit(
                            self._copy_hs_blocks,
                            attempt,
                            values[2 * offset : 2 * (offset + len(group))],
                            group,
                            first_block + first + offset,
                            outputs,
                            (first + offset) * self.block_size,
                        )
                    )
                for future in futures:
                    future.result()
        return outputs

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        metadata = cast(JointMetadata, self._get_connector_metadata())
        with self._lock:
            by_token = {a.token: a for a in self._attempts.values()}
            for req in metadata.requests:
                spec = req.load_spec
                if spec is None or not spec.can_load:
                    continue
                attempt = by_token[req.req_id]
                tokens = spec.kvpool_cached_tokens
                attempt.local_tokens = spec.vllm_cached_tokens
                external_tokens = tokens - attempt.local_tokens
                reserve = 3 * external_tokens * self._row_bytes + _HS_HEADER_ALLOWANCE
                pending = PendingRead(attempt, reserve, time.monotonic() + self.settings.load_timeout_seconds)
                pending.ordered_block_ids = tuple(
                    req.block_ids[0][attempt.local_tokens // self.block_size : tokens // self.block_size]
                )
                pending.block_ids = frozenset(pending.ordered_block_ids)
                # Saves have separate slots and workers, but a save's staging
                # reservation shares max_hs_bytes until it is released.
                if (
                    len(self._reads) >= self.settings.max_pending_transfers
                    or self._memory_used() + reserve > self.settings.max_hs_bytes
                ):
                    pending.fail("rejected")
                    pending.reserved_bytes = 0
                else:
                    self._reserved_bytes += reserve
                    assert self._read_executor is not None
                    pending.future = self._read_executor.submit(self._read_hs, attempt, tokens)
                self._reads[attempt.token] = pending
        # Even an HS admission failure drains the native KV operation before
        # allowing the scheduler to free its destination blocks.
        super().start_load_kv(forward_context, **kwargs)

    def _memory_used(self) -> int:
        return self._reserved_bytes + sum(a.rows.buffered_bytes for a in self._attempts.values() if a.rows)

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        with self._lock:
            retired = set(self._retired)
            self._retired.clear()
        native = super().get_transfer_results(retired)
        failed_blocks = super().get_block_ids_with_load_errors()
        finished, failed = set(), set()
        ready: list[tuple[str, PendingRead, CaptureTensors | None]] = []
        with self._lock:
            for token in native.failed_recving:
                if token in self._reads:
                    self._reads[token].fail("kv_error")
            for token in native.finished_recving:
                if token in self._reads:
                    self._reads[token].kv_done = True
            for token, pending in list(self._reads.items()):
                attempt = pending.attempt
                if pending.block_ids & failed_blocks:
                    pending.fail("kv_error")
                if time.monotonic() >= pending.deadline:
                    pending.fail("timeout")
                hs_done = pending.future is None or pending.future.done()
                tensors = None
                if not pending.failed and not attempt.cancelled and pending.future is not None and hs_done:
                    try:
                        tensors = pending.future.result()
                    except (ValueError, RuntimeError, OSError) as exc:
                        logger.warning("Mooncake HS read failed for %s: %s", attempt.req_id, exc)
                        pending.fail("hs_error")
                if pending.failed and not pending.failure_reported and not attempt.cancelled:
                    failed.add(attempt.req_id)
                    attempt.external_tokens = 0
                    pending.failure_reported = True
                    self._record_load(pending, pending.reason)
                if (pending.failed or attempt.cancelled) and pending.kv_done and not pending.completion_reported:
                    current = self._attempts.get(attempt.req_id)
                    if current is None or current.token == token:
                        finished.add(attempt.req_id)
                    pending.completion_reported = True
                if pending.kv_done and hs_done:
                    ready.append((token, pending, tensors))
        for token, pending, tensors in ready:
            attempt = pending.attempt
            if not pending.failed and not attempt.cancelled and self.local_prefix_caching:
                try:
                    if self._prefix_cache_promoter is None or tensors is None:
                        raise RuntimeError("Mooncake local prefix pool is not initialized")
                    self._prefix_cache_promoter(list(pending.ordered_block_ids), tensors)
                except ValueError as exc:
                    logger.warning("Mooncake HS promotion failed for %s: %s", attempt.req_id, exc)
                    pending.fail("promotion_error")
            with self._lock:
                current = self._attempts.get(attempt.req_id)
                active = current is attempt and not attempt.cancelled
                self._reserved_bytes -= pending.reserved_bytes
                if not pending.failed and active:
                    assert tensors is not None
                    if not self.local_prefix_caching:
                        attempt.rows = RequestHS(attempt.prompt_len, self.block_size, self.settings.max_hs_bytes)
                        attempt.rows.restore(tensors)
                    attempt.external_tokens = tensors["embedding"].shape[0]
                    self._record_load(pending, "ok")
                elif not pending.failure_reported:
                    if pending.failed and active:
                        failed.add(attempt.req_id)
                        attempt.external_tokens = 0
                        pending.failure_reported = True
                        self._record_load(pending, pending.reason)
                    else:
                        self._record_load(pending, "cancelled")
                if not pending.completion_reported and (current is None or current.token == token):
                    finished.add(attempt.req_id)
                del self._reads[token]
        with self._lock:
            for future, save in list(self._saves.items()):
                if future.done():
                    try:
                        future.result()
                    except (ValueError, RuntimeError, OSError) as exc:
                        logger.warning("Mooncake HS save skipped: %s", exc)
                    self._release_staging(save)
                    del self._saves[future]
        return KVConnectorTransferResults(finished_sending=set(), finished_recving=finished, failed_recving=failed)

    def _record_load(self, pending: PendingRead, status: str) -> None:
        """Report a load attempt's outcome; only ``ok`` restored its blocks."""
        blocks = len(pending.block_ids)
        restored = status == "ok"
        self._record(
            "joint_load",
            pending.started,
            blocks,
            nbytes=blocks * self.block_size * self._row_bytes if restored else 0,
            status=status,
            failed=0 if restored or status == "cancelled" else blocks,
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        # get_transfer_results consumes block-level failures and upgrades them
        # to whole-attempt failure so HS state and retry bypass stay coherent.
        return set()

    def _release_staging(self, save: PendingSave) -> None:
        with self._lock:
            save.blocks.clear()
            self._reserved_bytes -= save.reserved_bytes
            save.reserved_bytes = 0

    def _stop_saving(self, attempt: Attempt) -> None:
        with self._lock:
            if attempt.rows is not None:
                attempt.rows.save_enabled = False

    def _queue_save(self, save: PendingSave, previous: Future[bool] | None) -> None:
        """Count deferred saves against admission without occupying a worker."""
        result: Future[bool] = Future()
        self._saves[result] = save

        def finish(future: Future[bool]) -> None:
            if future.cancelled():
                self._release_staging(save)
                result.set_result(False)
            elif (error := future.exception()) is not None:
                result.set_exception(error)
            else:
                result.set_result(future.result())

        def submit(predecessor: Future[bool] | None) -> None:
            with self._lock:
                if result.done():
                    return
                if save.attempt.cancelled or (
                    predecessor is not None
                    and (predecessor.cancelled() or predecessor.exception() is not None or not predecessor.result())
                ):
                    # Resolve tails first so callbacks see completed results
                    # instead of recursively failing a long successor chain.
                    status = "cancelled" if save.attempt.cancelled else "skipped"
                    for future, pending in reversed(self._saves.items()):
                        if pending.attempt is save.attempt and not future.done():
                            blocks = len(pending.blocks)
                            self._record("hs_put", time.perf_counter(), blocks, status=status, failed=blocks)
                            self._release_staging(pending)
                            future.set_result(False)
                    return
                assert self._save_executor is not None
                self._save_executor.submit(self._save_hs, save).add_done_callback(finish)

        if previous is None:
            submit(None)
        else:
            previous.add_done_callback(submit)

    def _write_hs_block(
        self, store: Any, attempt: Attempt, block: tuple[int, int, CaptureTensors]
    ) -> tuple[list[str], str, bytes] | None:
        """Write one HS object; return its KV keys, completion key and digest."""
        assert self.connector_worker is not None
        start, _, tensors = block
        index = start // self.block_size
        block_hash = attempt.hashes[index]
        layout = self.connector_worker.token_dbs[0].store_layout
        kv_keys = [layout.key_for(shard, block_hash) for shard in layout.local_shard_ids]
        if not kv_keys:
            # With no KV object to wait for, readiness would be vacuous.
            return None
        key = hs_key(self.namespace, block_hash)
        spec = self._spec(block_hash, index)
        if store.put(key, encode_hs(spec, tensors)) != 0:
            return None
        # put(existing_key) is immutable in the pinned Store. Read the actual
        # winner so concurrent duplicate writers publish its digest.
        actual = store.get(key)
        if not isinstance(actual, bytes) or not actual:
            return None
        decode_hs(actual, spec)
        return kv_keys, key + ":ready", hashlib.sha256(actual).digest()

    def _save_hs(self, save: PendingSave) -> bool:
        """Write HS objects, then publish each completion record after its KV.

        Successors are submitted only after this save completes successfully,
        so a failed block stops queued successors and future capture staging.
        Tensors and their staging reservation are released before waiting for
        native KV objects, so a slow KV write holds only this save worker.
        """
        assert self.connector_worker is not None
        attempt = save.attempt
        store = self.connector_worker.store
        total = len(save.blocks)
        commits: list[tuple[list[str], str, bytes]] = []
        try:
            complete = True
            started = time.perf_counter()
            try:
                # Indexing leaves no tensor reference in this frame for the KV wait.
                for position in range(total):
                    if attempt.cancelled:
                        return False
                    written = self._write_hs_block(store, attempt, save.blocks[position])
                    if written is None:
                        self._stop_saving(attempt)
                        complete = False
                        break
                    commits.append(written)
            finally:
                self._record(
                    "hs_put",
                    started,
                    total,
                    nbytes=len(commits) * self.block_size * self._row_bytes,
                    status=self._save_status(attempt, len(commits), total),
                    failed=total - len(commits),
                )
            self._release_staging(save)
            # HS serialization and Store writes must not consume the KV wait.
            deadline = time.monotonic() + self.settings.load_timeout_seconds
            # Preserve successful leading blocks even if a later write failed.
            started, written_blocks, published = time.perf_counter(), len(commits), 0
            try:
                while commits and not attempt.cancelled and time.monotonic() < deadline:
                    exists = store.batch_is_exist([key for keys, _, _ in commits for key in keys])
                    ready = offset = 0
                    for keys, _, _ in commits:
                        end = offset + len(keys)
                        if len(exists) < end or any(value != 1 for value in exists[offset:end]):
                            break
                        ready += 1
                        offset = end
                    for _, ready_key, digest in commits[:ready]:
                        if attempt.cancelled:
                            return False
                        self._publish_ready(store, ready_key, digest)
                        published += 1
                    del commits[:ready]
                    if commits:
                        time.sleep(_KV_POLL_SECONDS)
            finally:
                if written_blocks:
                    # The duration is how long these blocks took to become
                    # reusable: it includes the wait for their native KV objects.
                    self._record(
                        "hs_commit",
                        started,
                        written_blocks,
                        status=self._save_status(attempt, published, written_blocks),
                        failed=written_blocks - published,
                    )
            if commits:
                self._stop_saving(attempt)
            return complete and not commits and not attempt.cancelled
        except (ValueError, RuntimeError, OSError):
            self._stop_saving(attempt)
            raise
        finally:
            self._release_staging(save)

    @staticmethod
    def _save_status(attempt: Attempt, done: int, total: int) -> str:
        return "ok" if done == total else "cancelled" if attempt.cancelled else "partial_failure"

    @staticmethod
    def _publish_ready(store: Any, ready_key: str, digest: bytes) -> None:
        previous = store.get(ready_key)
        # HS can be evicted independently of its completion record. A refilled
        # object needs a new record; immutable put alone would preserve the
        # old digest and poison every later hit.
        if previous and previous != digest:
            if store.remove(ready_key, force=True) != 0:
                raise RuntimeError("Mooncake HS completion record replacement failed")
        if store.put(ready_key, digest) != 0:
            raise RuntimeError("Mooncake HS completion record write failed")

    def capture_step(
        self, req_id: str, attempt_id: str, start_token: int, prompt_len: int, tensors: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor] | None:
        with self._lock:
            attempt = self._attempts.get(req_id)
            if attempt is None or attempt.cancelled or attempt.token != attempt_id:
                return None
            if attempt.rows is None:
                attempt.rows = RequestHS(prompt_len, self.block_size, self.settings.max_hs_bytes)
                if self.local_prefix_caching:
                    attempt.rows.skip_prefix(start_token)
            fresh_end = min(prompt_len, start_token + tensors["embedding"].shape[0])
            computed = max(0, fresh_end - start_token)
            attempt.recomputed_tokens += computed
            if not attempt.hits_reported:
                attempt.hits_reported = True
                attempt.local_tokens = min(attempt.local_tokens, start_token, prompt_len)
                attempt.external_tokens = min(
                    attempt.external_tokens, max(0, min(start_token, prompt_len) - attempt.local_tokens)
                )
                for source, count in (("local", attempt.local_tokens), ("external", attempt.external_tokens)):
                    self._record("prefix_tokens", time.perf_counter(), count, status=source)
            if computed:
                self._record("prefix_tokens", time.perf_counter(), computed, status="recomputed")
            # Saving is best effort; output assembly is mandatory. Budget the
            # block copies before RequestHS stages this step's captures.
            fresh_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
            if self._memory_used() + 3 * fresh_bytes > self.settings.max_hs_bytes:
                attempt.rows.save_enabled = False
            merged = attempt.rows.append(start_token, tensors)
            blocks = attempt.rows.pop_blocks()
            reserve = (
                3 * sum(t.numel() * t.element_size() for _, _, group in blocks for t in group.values())
                + _HS_HEADER_ALLOWANCE
            )
            if blocks:
                if (
                    len(self._saves) < self.settings.max_pending_transfers
                    and self._memory_used() + reserve <= self.settings.max_hs_bytes
                ):
                    self._reserved_bytes += reserve
                    save = PendingSave(attempt, blocks, reserve)
                    previous = next(
                        (future for future, pending in reversed(self._saves.items()) if pending.attempt is attempt),
                        None,
                    )
                    self._queue_save(save, previous)
                else:
                    # Lookups stop at the first missing block, so blocks
                    # after a dropped one would be stored but never reused.
                    attempt.rows.save_enabled = False
                    self._record("hs_put", time.perf_counter(), len(blocks), status="skipped", failed=len(blocks))
            if self.local_prefix_caching:
                return merged
            # Preemption rebuilds KV/HS, but the downstream accumulator still
            # owns already published rows. Keep its watermark across attempts.
            end = start_token + tensors["embedding"].shape[0]
            merged_start = end - merged["embedding"].shape[0]
            delivered = self._delivered_until.get(req_id, 0)
            trim = min(merged["embedding"].shape[0], max(0, delivered - merged_start))
            if merged_start > delivered:
                raise ValueError("Mooncake handoff would omit prompt rows")
            self._delivered_until[req_id] = max(delivered, end)
            if trim:
                merged = {name: tensor[trim:] for name, tensor in merged.items()}
            return merged

    def shutdown(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        with self._lock:
            # Saves of normally finished requests may still wait for KV.
            for attempt in [*self._attempts.values(), *(save.attempt for save in self._saves.values())]:
                attempt.cancelled = True
        for executor in (self._read_executor, self._save_executor):
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        super().shutdown()
        with self._lock:
            self._attempts.clear()
            self._delivered_until.clear()
            self._reads.clear()
            self._saves.clear()
            self._reserved_bytes = 0
