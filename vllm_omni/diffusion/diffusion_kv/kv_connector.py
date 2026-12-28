# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Assemble native vLLM KV connectors for Scheduler-owned diffusion pages."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_transfer_state import ensure_kv_transfer_initialized, ensure_kv_transfer_shutdown
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput

from vllm_omni.diffusion.diffusion_kv.layout import adopt_kv_cache_layout

if TYPE_CHECKING:
    import zmq.asyncio
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import PeerKey, SendBlockMeta
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeXferMetadata,
        TransferPlan,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest
    from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput

logger = init_logger(__name__)

_CFG_ROW_COUNT_ERROR = "Inconsistent Mooncake CFG receive count"


class KVTransferRegistrationError(ValueError):
    """A failed handoff whose destination pages have not been dispatched."""


def native_prefetch_enabled(od_config: OmniDiffusionConfig) -> bool:
    """Validate the opt-in GPU consumer implementation before allocating pages."""
    config = getattr(od_config, "kv_transfer_config", None)
    if not isinstance(config, KVTransferConfig):
        return False
    extra = config.kv_connector_extra_config or {}
    enabled = extra.get("enable_kv_async_prefetch", False)
    if not isinstance(enabled, bool):
        raise ValueError("enable_kv_async_prefetch must be a boolean")
    if not enabled:
        return False
    from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
    from vllm_omni.platforms import current_omni_platform

    if (
        not current_omni_platform.is_cuda()
        or config.kv_connector != "MooncakeConnector"
        or config.kv_role != "kv_consumer"
        or extra.get("mooncake_protocol", "rdma") != "tcp"
        or od_config.diffusion_kv_mode is not DiffusionKVCacheMode.PAGED_SCHEDULER
        or od_config.max_num_seqs != 1
        or getattr(od_config, "cfg_kv_collect_func", None) is not None
    ):
        raise ValueError(
            "Native KV prefetch requires CUDA, MooncakeConnector TCP consumer, "
            "paged_scheduler, max_num_seqs=1 and no CFG companion collector"
        )
    return True


def _post_forward(active_connector: ActiveKVConnector, finished_req_ids: set[str]) -> KVConnectorOutput:
    """Run ``post_forward`` and collect the transfer results it produced.

    With ``supports_transfer_polling`` connectors, vLLM 0.35 holds completions
    inside ``ActiveKVConnector`` and returns a virtually empty output; the
    step's ``ModelRunnerOutput`` takes them later. Omni's synchronous callers
    have no such output, so take the held results here through the public
    ``transfer_results_taker()`` API.
    """
    output = active_connector.post_forward(finished_req_ids)
    if output is None:  # disabled connector
        output = KVConnectorOutput()
    make_taker = getattr(active_connector, "transfer_results_taker", None)
    take = make_taker() if callable(make_taker) else None
    if take is None:  # not polling, or a pre-0.35 connector
        return output
    # Never hand the shared empty singleton to the taker: it writes to it.
    holder = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    holder.kv_connector_output = output
    take(holder)
    return output if holder.kv_connector_output is None else holder.kv_connector_output


def _failed_receives(output: KVConnectorOutput) -> set[str]:
    # Loose fakes may omit either field. Connectors report a failed synchronous
    # load separately; a denoise step cannot use incomplete pages either way.
    failed: set[str] = set()
    for name in ("failed_recving", "failed_sync_recving"):
        value = getattr(output, name, None)
        if isinstance(value, (set, frozenset, list, tuple)):
            failed.update(value)
    return failed


@dataclass
class KVReceiveProgress:
    """Rank-local state survives consumption of Mooncake completion events."""

    submitted: set[str] = field(default_factory=set)
    received: set[str] = field(default_factory=set)
    sent: set[str] = field(default_factory=set)
    deadlines: dict[str, float] = field(default_factory=dict)

    def prepare(
        self, active_connector: ActiveKVConnector, output: DiffusionSchedulerOutput, timeout: float
    ) -> KVConnectorOutput:
        new_ids = output.kv_transfer_request_ids
        if new_ids & self.submitted:
            raise RuntimeError("Duplicate native KV receive submission")
        required = output.kv_required_request_ids or set()
        if not required.issubset(self.submitted | new_ids):
            raise RuntimeError("Required native KV receive was never submitted")
        if output.kv_connector_metadata is not None:
            active_connector.pre_forward(output)
        elif new_ids:
            raise RuntimeError("Native KV submission requires connector metadata")
        self.submitted.update(new_ids)
        self.deadlines.update(dict.fromkeys(new_ids, time.monotonic() + timeout))

        while True:
            # post_forward also consumes get_finished(); always retain its
            # events, including completions for a request not required yet.
            result = _post_forward(active_connector, output.kv_finished_request_ids)
            # A failed receive is also reported as finished; never credit it.
            failed = self.submitted & _failed_receives(result)
            if failed:
                raise RuntimeError(f"Diffusion KV connector failed to receive remote pages for {sorted(failed)}")
            # Cancelling a request before admission can send a zero-page
            # notification to release its producer. Its late acknowledgement
            # has no receive reservation and must not become a leaked record.
            self.received.update(self.submitted.intersection(result.finished_recving or ()))
            self.sent.update(self.submitted.intersection(result.finished_sending or ()))
            if result.invalid_block_ids:
                raise RuntimeError("Diffusion KV connector reported invalid remote pages")
            expired = {
                rid
                for rid, deadline in self.deadlines.items()
                if rid not in self.received and time.monotonic() >= deadline
            }
            if expired:
                raise TimeoutError(f"Timed out receiving diffusion KV for {sorted(expired)}")
            if required.issubset(self.received):
                break
            time.sleep(0.001)

        retired = output.kv_finished_request_ids
        if (retired & self.submitted) - self.received:
            raise RuntimeError("Cannot retire an unfinished native KV receive")
        self.submitted.difference_update(retired)
        self.received.difference_update(retired)
        self.sent.difference_update(retired)
        for rid in retired:
            self.deadlines.pop(rid, None)
        result.finished_recving = set(self.received)
        result.finished_sending = set(self.sent)
        return result


def mint_transfer_id(request_id: str) -> str:
    """Return the stable ticket shared by one AR -> Diffusion handoff."""

    return f"xfer-{request_id}"


def build_source_kv_transfer_params(
    *,
    transfer_id: str,
    remote_engine_id: str | None,
    remote_bootstrap_addr: str | None,
) -> dict[str, Any]:
    """Build the opaque producer-side metadata bag for an AR request."""

    params: dict[str, Any] = {
        "transfer_id": transfer_id,
        "do_remote_decode": True,
        "do_remote_prefill": False,
    }
    if remote_engine_id:
        params["remote_engine_id"] = remote_engine_id
    if remote_bootstrap_addr:
        params["remote_bootstrap_addr"] = remote_bootstrap_addr
    return params


def build_target_kv_transfer_params(
    *,
    source_params: Mapping[str, Any],
    remote_engine_id: str | None,
    remote_bootstrap_addr: str | None,
) -> dict[str, Any]:
    """Build the consumer-side metadata bag without interpreting pages."""

    params = dict(source_params)
    params["do_remote_prefill"] = True
    params["do_remote_decode"] = False
    if remote_engine_id:
        params["remote_engine_id"] = remote_engine_id
    if remote_bootstrap_addr:
        params["remote_bootstrap_addr"] = remote_bootstrap_addr
    return params


def bootstrap_addr_from_kv_transfer_config(kv_transfer_config: KVTransferConfig | None) -> str | None:
    """Read an optional connector bootstrap endpoint from native config."""

    if kv_transfer_config is None:
        return None
    extra_config = kv_transfer_config.kv_connector_extra_config or {}
    for key in ("bootstrap_addr", "prefill_bootstrap_addr", "mooncake_master"):
        value = extra_config.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def parse_kv_transfer_config(value: object | None) -> KVTransferConfig | None:
    """Normalize a YAML mapping or an existing native config."""

    if value is None:
        return None
    if isinstance(value, KVTransferConfig):
        _validate_kv_transfer_config(value)
        return value
    if isinstance(value, Mapping):
        payload = dict(value)
        if not payload:
            return None
        engine_id = payload.get("engine_id")
        if not isinstance(engine_id, str) or not engine_id.strip():
            raise ValueError("Diffusion native kv_transfer_config requires a non-empty engine_id")
        config = KVTransferConfig(**payload)
        _validate_kv_transfer_config(config)
        return config
    raise TypeError(f"kv_transfer_config must be a mapping or KVTransferConfig, got {type(value)!r}")


def create_scheduler_kv_connector(
    od_config: OmniDiffusionConfig,
    kv_cache_config: KVCacheConfig | None = None,
    vllm_config: VllmConfig | None = None,
) -> KVConnectorBase_V1 | None:
    """Create a Scheduler-role connector when native config is present."""

    kv_transfer_config = getattr(od_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return None
    if not isinstance(kv_transfer_config, KVTransferConfig):
        raise TypeError(
            f"Diffusion native kv_transfer_config must be KVTransferConfig, got {type(kv_transfer_config)!r}"
        )

    if kv_cache_config is None or vllm_config is None:
        raise ValueError("KV transfer requires paged_scheduler and a native cache configuration")
    connector = KVConnectorFactory.create_connector(
        config=vllm_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )
    logger.info(
        "Created KV connector (SCHEDULER role): connector=%s engine_id=%s",
        kv_transfer_config.kv_connector,
        kv_transfer_config.engine_id,
    )
    return connector


def init_worker_kv_connector(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> None:
    """Initialize the Worker-role connector with its rank-local cache plan."""

    if vllm_config.kv_transfer_config is None:
        return
    # Native connectors read the layout before the runner allocates KV pages.
    adopt_kv_cache_layout(vllm_config, kv_cache_config)
    import vllm.distributed.parallel_state as parallel_state

    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    # vLLM 0.29 Mooncake snapshots tp_rank/tp_size in its Worker constructor;
    # consumer receive/region mapping use those saved values, not get_tp_group.
    # Restrict this compatibility bridge to that connector and restore the
    # model's TP group even when construction fails. Never remap model TP for
    # the connector's entire lifetime (it would change model collectives).
    tp_group = parallel_state._TP
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if getattr(parallel_config, "prefill_context_parallel_size", 1) > 1 and tp_group.world_size == 1:
        if vllm_config.kv_transfer_config.kv_connector != "MooncakeConnector":
            raise ValueError("Native SP KV transfer currently requires MooncakeConnector")
        parallel_state._TP = get_sp_group()
    try:
        ensure_kv_transfer_initialized(vllm_config, kv_cache_config)
    finally:
        parallel_state._TP = tp_group
    logger.info(
        "Initialized KV connector (WORKER role): connector=%s engine_id=%s",
        vllm_config.kv_transfer_config.kv_connector,
        vllm_config.kv_transfer_config.engine_id,
    )


def shutdown_kv_connector(*, scheduler_connector: KVConnectorBase_V1 | None = None) -> None:
    """Shutdown Worker and Scheduler connector objects idempotently."""

    if scheduler_connector is not None:
        scheduler_connector.shutdown()
    ensure_kv_transfer_shutdown()


def prepare_kv_requests(requests: tuple[DiffusionKVRequest, ...], params: Mapping[str, Any]) -> None:
    for request in requests:
        request.kv_transfer_params = dict(params)
        token_ids = request.prompt_token_ids
        assert token_ids is not None, "Native KV transfer requires prompt token IDs"
        num_tokens = min(len(token_ids), params["num_transfer_tokens"])
        request.prompt_token_ids = token_ids[:num_tokens]
        request.num_prompt_tokens = num_tokens


class _CFGRowClaims:
    """``SendBlockMeta.claimed_peers`` for a ticket that every CFG row of a peer pulls once."""

    def __init__(self, rows: int, claimed: Iterable[PeerKey]) -> None:
        self.rows = rows
        self._pulls = Counter(claimed)

    def __contains__(self, peer: PeerKey) -> bool:
        return self._pulls[peer] >= self.rows

    def add(self, peer: PeerKey) -> None:
        self._pulls[peer] += 1

    def discard(self, peer: PeerKey) -> None:
        if self._pulls[peer] > 0:
            self._pulls[peer] -= 1

    def clear(self) -> None:
        self._pulls.clear()


def install_mooncake_cfg_fanout(connector: KVConnectorBase_V1) -> None:
    """Account for multiple CFG destinations on one native Mooncake ticket.

    vLLM expects one pull per paired consumer rank: it sets ``need_send`` to
    the rank count and rejects a second pull of a ticket by the same rank. A CFG
    consumer pulls each ticket once per row. Adapt only this producer instance,
    after KV initialization and before serving requests. Keep the upstream
    address planning, transport, timeout and completion code intact.
    """
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import MooncakeConnector

    if not isinstance(connector, MooncakeConnector):
        return
    worker = connector.connector_worker
    if worker is None or worker.is_kv_consumer or getattr(worker, "_omni_cfg_fanout_installed", False):
        return
    send_kv_to_decode = worker.send_kv_to_decode
    resolve_need_send = worker.resolve_need_send
    plan_writes = worker._plan_writes
    # Rows per ticket in the message the current sender task handles.
    message_rows: ContextVar[Counter[str]] = ContextVar("mooncake_cfg_message_rows")

    async def send_with_fanout(identity: bytes, sock: zmq.asyncio.Socket, meta: MooncakeXferMetadata) -> None:
        # commit_kv_load registers all rows before build_connector_meta. Thus
        # each rank's message contains the complete row set for each ticket,
        # including empty-block notifications. Count the full message, not
        # just the subset whose producer-ready events fired in one iteration.
        token = message_rows.set(Counter(transfer_id for transfer_id, _ in meta.req_blocks.values()))
        try:
            await send_kv_to_decode(identity, sock, meta)
        finally:
            message_rows.reset(token)

    def resolve_with_fanout(
        send_meta: SendBlockMeta, remote_tp_ranks: list[int], remote_pp_size: int = 1, remote_pcp_size: int = 1
    ) -> None:
        # Upstream calls this once per ticket, right after its first pull is
        # claimed and before it looks at the next row, all without an await.
        resolve_need_send(send_meta, remote_tp_ranks, remote_pp_size, remote_pcp_size)
        rows = message_rows.get()[send_meta.transfer_id]
        send_meta.need_send *= rows
        send_meta.claimed_peers = _CFGRowClaims(rows, send_meta.claimed_peers)  # type: ignore[assignment]

    def plan_with_fanout(
        ready_reqs: list[tuple[str, SendBlockMeta]], meta: MooncakeXferMetadata, plan: TransferPlan
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str | None]:
        rows_per_ticket = message_rows.get()
        for _, send_meta in ready_reqs:
            claims = send_meta.claimed_peers
            if isinstance(claims, _CFGRowClaims) and claims.rows != rows_per_ticket[send_meta.transfer_id]:
                # Use the upstream transfer-error path: it decrements sending
                # without incrementing sent, so a malformed rank cannot free
                # source pages still needed by another rank.
                empty = np.empty(0, dtype=np.uint64)
                return empty, empty, empty, [req_id for req_id, _ in ready_reqs], _CFG_ROW_COUNT_ERROR
        return plan_writes(ready_reqs, meta, plan)

    worker.send_kv_to_decode = send_with_fanout  # type: ignore[method-assign]
    worker.resolve_need_send = resolve_with_fanout  # type: ignore[method-assign]
    worker._plan_writes = plan_with_fanout  # type: ignore[method-assign]
    setattr(worker, "_omni_cfg_fanout_installed", True)


def validate_kv_transfer_boundaries(requests: tuple[DiffusionKVRequest, ...], matched_tokens: list[int]) -> None:
    """Validate every CFG row before reserving or registering destination pages."""
    for request, num_tokens in zip(requests, matched_tokens, strict=True):
        params = request.kv_transfer_params
        if num_tokens <= 0 or params is None:
            continue
        transfer_tokens = params.get("num_transfer_tokens")
        if type(transfer_tokens) is not int or not num_tokens <= transfer_tokens <= request.num_tokens:
            raise KVTransferRegistrationError(
                "Diffusion KV transfer boundary must cover the reusable prefix "
                f"without exceeding the allocated sequence: reusable={num_tokens}, "
                f"transfer={transfer_tokens!r}, allocated={request.num_tokens}"
            )


def commit_kv_load(
    connector: KVConnectorBase_V1,
    manager: KVCacheManager,
    requests: tuple[DiffusionKVRequest, ...],
    matched_tokens: list[int],
) -> set[str]:
    expected = set()
    allocations = []
    # All rows sharing a transfer_id must reach the same connector metadata:
    # the producer uses this complete per-rank row set for fan-out accounting.
    # Validate every CFG row before mutating any connector state.
    validate_kv_transfer_boundaries(requests, matched_tokens)
    for request, num_tokens in zip(requests, matched_tokens, strict=True):
        blocks = manager.get_blocks(request.request_id)
        # Mooncake's producer advertises complete physical blocks. Keep every
        # CFG receiver on that same block boundary so the native connector can
        # use its normal one-to-one page mapping even when the branches have
        # different logical prefix lengths. Bytes beyond ``num_tokens`` are
        # not marked computed and are overwritten by the DiT prefill.
        transfer_tokens = num_tokens
        if num_tokens > 0 and request.kv_transfer_params is not None:
            transfer_tokens = request.kv_transfer_params["num_transfer_tokens"]
        prefix_blocks = KVCacheBlocks(
            tuple(
                group[: (transfer_tokens + kv_cache_group.block_size - 1) // kv_cache_group.block_size]
                for group, kv_cache_group in zip(blocks.blocks, manager.kv_cache_config.kv_cache_groups, strict=True)
            )
        )
        allocations.append((request, prefix_blocks, num_tokens))
    try:
        for request, prefix_blocks, num_tokens in allocations:
            connector.update_state_after_alloc(request, prefix_blocks, num_tokens)
            request.num_computed_tokens = num_tokens
            if request.kv_transfer_params is not None:
                expected.add(request.request_id)
    except Exception as exc:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import MooncakeConnector
        from vllm.v1.request import RequestStatus

        if not isinstance(connector, MooncakeConnector):
            # Unknown connectors may have started I/O during registration.
            raise
        # Mooncake only queues metadata here; no Worker has seen addresses yet.
        # Re-arm its pre-scheduling abort hook to replace even partially
        # registered CFG receives with empty-block notifications to the producer.
        for request in requests:
            if request.kv_transfer_params is not None:
                request.kv_transfer_params["do_remote_prefill"] = True
                request.status = RequestStatus.FINISHED_ABORTED
                delay_free, _ = connector.request_finished(request, [])
                if delay_free:
                    raise RuntimeError("Connector could not cancel an undispatched KV load") from exc
        raise KVTransferRegistrationError(f"Could not register diffusion KV receive: {exc}") from exc
    return expected


def wait_for_kv_load(
    active_connector: ActiveKVConnector, scheduler_output: DiffusionSchedulerOutput, timeout: float
) -> KVConnectorOutput:
    connector = active_connector.kv_connector
    active_connector.pre_forward(scheduler_output)
    pending = set(scheduler_output.kv_transfer_request_ids)
    finished_ids = scheduler_output.kv_finished_request_ids
    if not pending:
        output = _post_forward(active_connector, finished_ids)
        if failed := _failed_receives(output):
            raise RuntimeError(f"Diffusion KV connector failed to receive remote pages for {sorted(failed)}")
        if output.invalid_block_ids:
            raise RuntimeError("Diffusion KV connector reported invalid remote pages")
        return output

    received: set[str] = set()
    sent: set[str] = set()
    deadline = time.monotonic() + timeout
    while True:
        finished_sending, finished_recving = connector.get_finished(finished_ids)
        sent.update(finished_sending or ())
        received.update(finished_recving or ())
        pending.difference_update(received)
        if connector.get_block_ids_with_load_errors():
            raise RuntimeError("Diffusion KV connector reported invalid remote pages")
        if not pending:
            break
        if time.monotonic() >= deadline:
            # A timeout is not a cancellation acknowledgement. Return partial
            # completion; Scheduler quarantines the remaining destination pages.
            break
        time.sleep(0.001)
    output = _post_forward(active_connector, finished_ids)
    # get_finished() above reports a failed receive as finished; the failure
    # itself only arrives with the transfer results collected here.
    if failed := _failed_receives(output):
        raise RuntimeError(f"Diffusion KV connector failed to receive remote pages for {sorted(failed)}")
    output.finished_sending = sent | (output.finished_sending or set())
    output.finished_recving = received | (output.finished_recving or set())
    if output.invalid_block_ids:
        raise RuntimeError("Diffusion KV connector reported invalid remote pages")
    return output


def _validate_kv_transfer_config(config: KVTransferConfig) -> None:
    if getattr(config, "enable_kv_checksum", False):
        raise ValueError("Diffusion native kv_transfer_config does not support enable_kv_checksum=True yet")
    engine_id = config.engine_id
    if not isinstance(engine_id, str) or not engine_id.strip():
        raise ValueError("Diffusion native kv_transfer_config requires a non-empty engine_id")
    extra_config = config.kv_connector_extra_config or {}
    timeout = extra_config.get("transfer_timeout", 60.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Diffusion transfer_timeout must be a positive finite number of seconds")
    if config.kv_connector is not None and config.kv_role is None:
        raise ValueError("Diffusion native kv_transfer_config requires kv_role when kv_connector is set")
    if config.kv_role not in (None, "kv_consumer", "kv_producer", "kv_both"):
        raise ValueError(f"Unsupported KV connector role: {config.kv_role!r}")
