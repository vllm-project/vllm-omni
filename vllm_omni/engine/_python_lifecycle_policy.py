# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Python request lifecycle policy for ``OrchestratorBase``.

``PythonLifecyclePolicy`` is selected when the Python control backend is
active. Its methods have the names, keyword arguments and results of the
``_omni_control.LifecyclePolicy`` methods, so the orchestrator applies one set
of failure effects for either backend. The module depends only on the
standard library.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.inputs.data import OmniSamplingParams


@dataclass(frozen=True, slots=True)
class LifecycleFailure:
    """Request-scoped failure.

    ``kind`` is ``dead_stage``, ``dead_replica`` or ``client_error``. A client
    error without ``status_code`` keeps the caller's default status and type.
    """

    kind: str
    stage_id: int
    replica_id: int | None = None
    attributed: bool = False
    message: str | None = None
    status_code: int | None = None
    error_type: str | None = None
    release_owners: bool = False


@dataclass(frozen=True, slots=True)
class AdmissionRejection:
    failure: LifecycleFailure
    release_artifacts_first: bool


@dataclass(frozen=True, slots=True)
class ContinuationPlan:
    failure: LifecycleFailure | None
    final_stage_id: int | None = None
    yield_stage_id: int | None = None
    stale_metadata: bool | None = None


@dataclass(frozen=True, slots=True)
class DispatchFailurePlan:
    log_level: int | None
    log_message: str | None
    failure: LifecycleFailure


def _dead_stage(stage_id: int) -> LifecycleFailure:
    return LifecycleFailure("dead_stage", stage_id)


def _bad_request(stage_id: int, message: str) -> LifecycleFailure:
    return LifecycleFailure("client_error", stage_id, message=message)


def _submit_gate(
    orchestrator: Orchestrator, stage_id: int, *, run_request: bool, async_chunk: bool
) -> LifecycleFailure | None:
    if not orchestrator.stage_pools[stage_id].live_replica_ids():
        return _dead_stage(stage_id)
    if run_request and async_chunk:
        return _bad_request(stage_id, "Async chunking is not supported for individual stage processing")
    return None


def _sampling_rejection(
    orchestrator: Orchestrator,
    sampling_params_list: Sequence[OmniSamplingParams],
    stage_id: int,
    final_stage_id: int,
    resumable: bool,
) -> str | None:
    # The stage pool fans out n > 1 on any LLM stage, but only the entry stage's samples have a consumer.
    for later_stage_id in range(stage_id + 1, min(final_stage_id, len(sampling_params_list) - 1) + 1):
        later_n = getattr(sampling_params_list[later_stage_id], "n", 1) or 1
        if later_n > 1:
            return f"n > 1 is supported only on the entry stage {stage_id}; stage {later_stage_id} has n={later_n}"
    entry_params = sampling_params_list[stage_id]
    entry_n = getattr(entry_params, "n", 1) or 1
    if entry_n > 1:
        # An LLM stage returns its n samples as one output; later stages cannot take one input per sample,
        # except a diffusion stage that receives one KV per sample from this stage.
        if final_stage_id != stage_id and not orchestrator._feeds_per_sample_kv_stage(stage_id, final_stage_id):
            return (
                f"n > 1 is supported only when stage {stage_id} gives the final output; this request continues "
                f"to stage {final_stage_id}"
            )
        # The diffusion stage holds every sample's KV prefix at once: no more samples than the
        # sending stage runs requests at a time.
        if final_stage_id != stage_id and entry_n > (limit := orchestrator._per_sample_kv_limit(stage_id)):
            return f"n={entry_n} exceeds stage {stage_id}'s max_num_seqs={limit} for per-sample KV transfer"
        # Streaming-input errors take the segment path, which does not resolve samples to their request.
        if resumable:
            return "n > 1 is not supported for streaming (resumable) input"
        # Output watermarking tracks the request, not its samples.
        if orchestrator.stage_pools[stage_id].will_watermark(entry_params):
            return f"n > 1 is not supported with output watermarking on stage {stage_id}"
    return None


class PythonLifecyclePolicy:
    """Stateless admission, continuation and dispatch-failure decisions."""

    @staticmethod
    def admit(
        orchestrator: Orchestrator,
        sampling_params_list: Sequence[OmniSamplingParams],
        *,
        entry_stage_id: int,
        final_stage_id: int,
        resumable: bool,
        run_request: bool,
        async_chunk: bool,
    ) -> AdmissionRejection | None:
        """Admit a new request at its entry stage, or return its rejection.

        Submit-gate failures run before the artifact dirs are released; the
        streaming-input and sample fan-out rules run after.
        """
        failure = _submit_gate(orchestrator, entry_stage_id, run_request=run_request, async_chunk=async_chunk)
        if failure is not None:
            return AdmissionRejection(failure, release_artifacts_first=False)
        reason = None
        if resumable:
            reason = orchestrator._streaming_input_rejection(entry_stage_id, final_stage_id)
        if reason is None:
            reason = _sampling_rejection(orchestrator, sampling_params_list, entry_stage_id, final_stage_id, resumable)
        if reason is None:
            return None
        return AdmissionRejection(_bad_request(entry_stage_id, reason), release_artifacts_first=True)

    @staticmethod
    def plan_continuation(
        orchestrator: Orchestrator, *, receiver_stage_id: int, num_stages: int, async_chunk: bool
    ) -> ContinuationPlan:
        """Place a run request continuing at ``receiver_stage_id``; run requests end at the last stage."""
        failure = _submit_gate(orchestrator, receiver_stage_id, run_request=True, async_chunk=async_chunk)
        if failure is not None:
            return ContinuationPlan(failure)
        pools = orchestrator.stage_pools
        final_stage_id = num_stages - 1
        yield_stage_id = receiver_stage_id if receiver_stage_id < final_stage_id else None
        stale_metadata = None
        if pools[receiver_stage_id].stage_type == "llm":
            # Like the entry stage, a yielding stage returns its payload when the next stage takes a full payload.
            stale_metadata = yield_stage_id is not None and pools[yield_stage_id + 1].takes_full_payload_input
        return ContinuationPlan(None, final_stage_id, yield_stage_id, stale_metadata)

    @staticmethod
    def plan_dispatch_failure(
        error_kind: str,
        *,
        operation: str,
        request_id: str,
        stage_id: int,
        error: str,
        bound_replica_id: int | None = None,
        pinned_replica_id: int | None = None,
        live_replica_ids: Sequence[int] = (),
        session_owned: bool = False,
        status_code: int | None = None,
        error_type: str | None = None,
    ) -> DispatchFailurePlan:
        """Plan the failure of a dispatch that raised.

        A dead replica is targeted by its session pin first, then by the
        dispatched binding while it is still live; otherwise the stage is
        treated as unavailable.
        """
        prefix = f"[Orchestrator] {operation} dispatch for req={request_id}"
        if error_kind == "native_kv_handoff":
            failure = LifecycleFailure(
                "client_error",
                stage_id,
                message=error,
                status_code=502,
                error_type="NativeKVHandoffError",
                release_owners=True,
            )
            return DispatchFailurePlan(None, None, failure)
        if error_kind == "stage_unavailable":
            message = f"{prefix} hit unavailable stage-{stage_id}: {error}"
            return DispatchFailurePlan(logging.ERROR, message, _dead_stage(stage_id))
        if error_kind == "engine_dead":
            if pinned_replica_id is not None:
                return DispatchFailurePlan(None, None, LifecycleFailure("dead_replica", stage_id, pinned_replica_id))
            message = f"{prefix} hit dead stage-{stage_id} replica-{bound_replica_id}: {error}"
            if bound_replica_id is not None and bound_replica_id in live_replica_ids:
                failure = LifecycleFailure("dead_replica", stage_id, bound_replica_id, attributed=True)
            else:
                failure = _dead_stage(stage_id)
            return DispatchFailurePlan(logging.ERROR, message, failure)
        if error_kind == "client":
            message = f"{prefix} rejected by stage-{stage_id}: {error}"
            failure = LifecycleFailure(
                "client_error",
                stage_id,
                message=error,
                status_code=status_code,
                error_type=error_type,
                release_owners=session_owned,
            )
            return DispatchFailurePlan(logging.WARNING, message, failure)
        if error_kind == "overflow":
            message = f"{prefix} hit an unserializable value on stage-{stage_id}: {error}"
            failure = _bad_request(stage_id, f"Request contains a value that cannot be serialized: {error}")
            return DispatchFailurePlan(logging.WARNING, message, failure)
        raise ValueError(f"unknown dispatch error kind {error_kind!r}")

    @staticmethod
    def stranded_requests(
        requests: Iterable[tuple[str, OrchestratorRequestState]],
        pool: StagePool,
        *,
        stage_id: int,
        replica_id: int,
        stage_has_live: bool,
    ) -> Iterator[str]:
        """Lazily yield the ids stranded when ``replica_id`` of ``stage_id`` was lost."""
        return (
            req_id
            for req_id, req_state in requests
            if stage_id in req_state.stage_submit_ts
            and (pool.get_bound_replica_id(req_id) == replica_id or not stage_has_live)
        )
