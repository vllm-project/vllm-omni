# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVBatchMetadata, DiffusionKVMetadata
from vllm_omni.diffusion.request import OmniDiffusionRequest

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata

    from vllm_omni.diffusion.attention.schedule import AttentionSchedule, AttentionSigmaSchedule
    from vllm_omni.diffusion.diffusion_kv.request import DiffusionKVRequest
    from vllm_omni.diffusion.interaction.types import InteractionBoundaryContext


class DiffusionRequestStatus(enum.IntEnum):
    """Request status tracked by diffusion scheduler."""

    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()

    # if any status is after or equal to FINISHED_COMPLETED, it is considered finished
    FINISHED_COMPLETED = enum.auto()
    FINISHED_ABORTED = enum.auto()
    FINISHED_ERROR = enum.auto()

    @staticmethod
    def is_finished(status: DiffusionRequestStatus) -> bool:
        return status >= DiffusionRequestStatus.FINISHED_COMPLETED


@dataclass(frozen=True)
class _AdmissionWaitDecision:
    """Internal scheduler policy for delaying the next admission wave."""

    should_wait: bool
    deadline: float | None = None
    stable_window_s: float = 0.0
    max_batch: int = 1


@dataclass(frozen=True, eq=True)
class StepBatchSamplingParamsKey:
    """Denoise step level Batch-compatibility key derived from ``OmniDiffusionSamplingParams``.

    Only requests with the same key can be batched together.
    Fields not included here are treated as request-local and do not
    participate in the current homogeneous batching policy.
    """

    # Packed and ordinary dense requests never share an execution contract.
    mixfusion_key: tuple | None = None

    # Spatial / temporal shape.
    height: int | None = None
    width: int | None = None
    num_frames: int = 1
    resolution: int | str | None = None
    fps: int | None = None
    frame_rate: float | None = None
    boundary_ratio: float | None = None

    # CFG / guidance.
    do_classifier_free_guidance: bool = False
    guidance_scale: float = 0.0
    guidance_scale_provided: bool = False
    guidance_scale_2: float | None = None
    guidance_rescale: float = 0.0
    true_cfg_scale: float | None = None
    cfg_normalize: bool = False

    # Request-scoped execution policy. A batch must use one quality mode
    # because model acceleration hooks are shared by the whole worker batch.
    quality: str | None = None

    # Step-mode engines can admit a model-specific full-forward fallback. Do
    # not mix it with state-driven denoising in one scheduler wave.
    use_step_execution: bool = True

    # Pipeline-specific structure populated during preprocessing. This keeps
    # model-owned settings that must be homogeneous (for example BAGEL CFG
    # scales and renormalization) out of the generic sampling-params schema.
    condition_key: tuple[Any, ...] | None = None

    # Output count. Requests with different num_outputs_per_prompt produce
    # differently shaped outputs and cannot share a batch.
    num_outputs_per_prompt: int = 1

    # LoRA identity. Requests with different adapter combinations or scales
    # must run in separate batches so the worker can activate exactly one
    # adapter (or one composed multi-LoRA adapter) per step. Normalized via
    # ``build_lora_batch_key``; None when no LoRA is active.
    lora_key: tuple[tuple[int, float], ...] | None = None

    # Same resolved request schedules, and step-range source, as the request-batch key.
    attention_schedule: AttentionSchedule = ()
    attention_schedule_explicit: bool = False
    attention_sigma_schedule: AttentionSigmaSchedule = ()


@dataclass(frozen=True, eq=True)
class RequestBatchSamplingParamsKey:
    """Request level Batch-compatibility key derived from ``OmniDiffusionSamplingParams``.

    Only request-batch-wide fields belong here. Request-local values such as
    seeds, generators, latent tensors, timesteps, and request-local
    ``extra_args`` are read per request from
    ``DiffusionRequestBatch.sampling_params_list``. Structural ``extra_args``
    that affect batching are listed explicitly below.
    """

    # Spatial / temporal shape.
    height: int | None = None
    width: int | None = None
    num_frames: int = 1
    resolution: int = 640
    fps: int | None = None
    frame_rate: float | None = None
    boundary_ratio: float | None = None

    # CFG / guidance.
    do_classifier_free_guidance: bool = False
    guidance_scale: float = 0.0
    guidance_scale_provided: bool = False
    guidance_scale_2: float | None = None
    guidance_scale_2_provided: bool = False
    guidance_rescale: float = 0.0
    true_cfg_scale: float | None = None
    cfg_normalize: bool = False
    strength: float | None = None

    # Scheduling / output shape.
    num_inference_steps: int | None = None
    sigmas: list[float] | None = None
    max_sequence_length: int | None = None
    num_outputs_per_prompt: int = 1
    eta: float = 0.0
    decode_timestep: float | list[float] | None = None
    decode_noise_scale: float | list[float] | None = None
    output_type: str | None = None

    # Model-specific batch defaults used by request-mode pipelines.
    layers: int = 4
    use_en_prompt: bool = False

    # Request-scoped execution policy. Keep accelerated and reference-path
    # requests in separate worker batches. ``None`` delegates the default to
    # the model and must remain distinct from explicit ``lossless``.
    quality: str | None = None

    # Wan scheduler structure is carried through extra_args. Requests using
    # different solvers or flow shifts must not share a request batch.
    sample_solver: str | None = None
    flow_shift: float | None = None

    # Names of non-None ``negative_*`` prompt fields. Negative text,
    # embeddings, masks, and pooled embeddings can select a pipeline's CFG
    # branches independently of do_classifier_free_guidance. Compare their
    # presence conservatively alongside guidance fields to align forward counts.
    negative_conditioning: frozenset[str] = frozenset()

    # Pipeline-specific condition structure populated during preprocessing.
    # It prevents independently valid requests with incompatible conditions
    # from being admitted to the same request batch.
    condition_key: tuple[Any, ...] | None = None

    # LoRA identity. See StepBatchSamplingParamsKey.lora_key.
    lora_key: tuple[tuple[int, float], ...] | None = None

    # Rank-local DP shares weight collectives across requests and requires
    # identical full extra_args. The scheduler caches this at request addition;
    # ordinary request batching leaves it unset to allow request-local values.
    rank_local_dp_extra_args_signature: str | None = None

    # Text-encoder AllGather requires matching encoder forward counts across
    # DP ranks. Cached only when that mode is active.
    text_encoder_input_signature: tuple[bool, bool] | None = None

    # Request schedule resolved against the service default; () runs the baseline. Different ranges
    # must not share a batch.
    attention_schedule: AttentionSchedule = ()
    # Whether the request sent its schedule. An explicit schedule is checked against the step count and
    # an inherited default is not, so the two never share a batch even when their ranges are equal.
    attention_schedule_explicit: bool = False
    # Sigma windows resolved against the service default; () runs without them. Nothing checks
    # explicit windows differently from inherited ones, so an inherited default and the same windows
    # sent explicitly share a batch, and no source bit is kept for them.
    attention_sigma_schedule: AttentionSigmaSchedule = ()


@dataclass
class SchedulerRequestState:
    """Scheduler-owned state for one queued OmniDiffusionRequest."""

    request_id: str
    req: OmniDiffusionRequest
    sampling_params_key: StepBatchSamplingParamsKey | RequestBatchSamplingParamsKey | None = None
    diffusion_kv_requests: tuple[DiffusionKVRequest, ...] = ()
    status: DiffusionRequestStatus = DiffusionRequestStatus.WAITING
    error: str | None = None
    queued_at: float = 0.0
    # Request-mode admission must leave this request alone in its wave.
    requires_single_request: bool = False

    def is_finished(self) -> bool:
        return DiffusionRequestStatus.is_finished(self.status)


@dataclass
class NewRequestData:
    """Payload for a newly scheduled diffusion request.

    Carries the already-initialized request object so executors and workers do
    not re-run ``OmniDiffusionRequest.__post_init__`` and mutate sentinel-based
    fields like ``guidance_scale_provided``.
    """

    request_id: str
    req: OmniDiffusionRequest
    diffusion_kv_metadata: DiffusionKVMetadata | None = None

    @classmethod
    def from_state(
        cls,
        state: SchedulerRequestState,
        *,
        diffusion_kv_metadata: DiffusionKVMetadata | None = None,
    ) -> NewRequestData:
        return cls(
            request_id=state.request_id,
            req=state.req,
            diffusion_kv_metadata=diffusion_kv_metadata,
        )


def validate_new_request_data_identity(new_req: NewRequestData) -> None:
    """Ensure an envelope and its forwarded request describe the same request."""
    forwarded_request_id = new_req.req.request_id
    if new_req.request_id != forwarded_request_id:
        raise ValueError(
            "Diffusion request identity mismatch: "
            f"envelope request_id={new_req.request_id!r}, "
            f"forwarded request_id={forwarded_request_id!r}"
        )

    metadata = new_req.diffusion_kv_metadata
    if metadata is not None and metadata.request_id != forwarded_request_id:
        raise ValueError(
            "Diffusion request identity mismatch: "
            f"metadata request_id={metadata.request_id!r}, "
            f"forwarded request_id={forwarded_request_id!r}"
        )


@dataclass
class CachedRequestData:
    """Cached diffusion requests that only need their request ids resent."""

    request_ids: list[str]

    @classmethod
    def make_empty(cls) -> CachedRequestData:
        return cls(request_ids=[])


class KVPrefetchJob(TypedDict):
    """Descriptor for prefetching the next request's received KV cache."""

    request_id: str
    kv_sender_info: dict[str, Any]


@dataclass
class DiffusionSchedulerOutput:
    """Output of a single scheduling cycle."""

    # Stable scheduler-cycle diagnostics for engines, injected schedulers, and
    # instrumentation; they are intentionally retained even without a direct
    # production consumer for every field.
    step_id: int  # global step index
    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData
    finished_req_ids: set[str]
    num_running_reqs: int
    num_waiting_reqs: int
    # Execution mode only; the worker owns the packed tensor layout.
    use_mixfusion: bool = False
    # next request to background-prefetch KV
    kv_prefetch_job: KVPrefetchJob | None = None
    kv_connector_metadata: KVConnectorMetadata | None = None
    kv_transfer_request_ids: set[str] = field(default_factory=set)
    # None preserves the synchronous path; an empty set means submit/poll
    # without waiting. Transfer IDs above are submitted only once.
    kv_required_request_ids: set[str] | None = None
    kv_poll_only: bool = False
    # Read by vLLM's ActiveKVConnector.pre_forward: receives the Scheduler has
    # registered but not yet seen acknowledged by every rank, including
    # prefetches and drains. Always False without a Scheduler connector.
    has_pending_kv_transfers: bool = False
    # Keep background transfers out of the current request's Mooncake batch.
    kv_prefetch_connector_metadata: KVConnectorMetadata | None = None
    kv_prefetch_request_ids: set[str] = field(default_factory=set)
    # Connector lifecycle uses per-sequence IDs, not public request IDs.
    kv_finished_request_ids: set[str] = field(default_factory=set)
    # A single host-selected boundary decision is delivered to every Worker.
    step_resumes: dict[str, Literal["interaction", "timeout"]] = field(default_factory=dict)
    interaction_boundaries: dict[str, InteractionBoundaryContext] = field(default_factory=dict)
    kv_metadata_by_rank: tuple[dict[str, DiffusionKVMetadata], ...] = ()

    @property
    def kv_metadata(self) -> DiffusionKVBatchMetadata:
        return DiffusionKVBatchMetadata(
            shared={
                r.request_id: r.diffusion_kv_metadata
                for r in self.scheduled_new_reqs
                if r.diffusion_kv_metadata is not None
            },
            by_rank=self.kv_metadata_by_rank,
        )

    @property
    def has_sync_kv_loads(self) -> bool:
        # vLLM defers async submission until post_forward. The synchronous
        # receive loop must start its loads in pre_forward before polling.
        required = self.kv_required_request_ids
        return bool(self.kv_transfer_request_ids if required is None else required)

    @cached_property
    def scheduled_request_ids(self) -> list[str]:
        """
        All scheduled request ids in this cycle, including both new and cached ones.
        """
        return [
            *(req.request_id for req in self.scheduled_new_reqs),
            *self.scheduled_cached_reqs.request_ids,
        ]

    @property
    def num_scheduled_reqs(self) -> int:
        return len(self.scheduled_request_ids)

    @property
    def is_empty(self) -> bool:
        return (
            self.num_scheduled_reqs == 0
            and self.kv_connector_metadata is None
            and self.kv_prefetch_connector_metadata is None
            and not self.kv_required_request_ids
            and not self.kv_poll_only
        )
