# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared stage-client typing for vLLM-Omni runtime surfaces."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequest

    from vllm_omni.engine import PayloadSenderInfo
    from vllm_omni.engine.messages import TextInputUpdate
    from vllm_omni.inputs.data import (
        OmniDiffusionSamplingParams,
        OmniInteractionPrompt,
        OmniPromptType,
    )
    from vllm_omni.outputs import OmniRequestOutput

from vllm_omni.inputs.data import OmniSamplingParams
from vllm_omni.outputs.output_metadata import FinalOutputModalityType

WEIGHT_TRANSFER_RPC_METHODS = frozenset(
    {
        "init_weight_transfer_engine",
        "start_weight_update",
        "start_weight_update_with_id",
        "update_weights",
        "finish_weight_update",
        "finish_weight_update_with_id",
        "abort_weight_update",
    }
)


class StageClient(Protocol):
    """Shared metadata and lifecycle surface for all stage clients.

    This protocol intentionally covers the common attributes consumed by
    orchestration and entrypoint code. Backend-specific request APIs stay
    typed with the concrete client union.
    """

    stage_id: int
    replica_id: int
    stage_type: str
    model_stage: str | None
    final_output: bool
    final_output_type: FinalOutputModalityType | None
    default_sampling_params: OmniSamplingParams
    mrv2_unsupported_sampling_params: tuple[str, ...]
    prompt_transform_func: Any | None
    prompt_expand_func: Any | None
    requires_multimodal_data: bool
    custom_process_input_func: Any | None
    engine_input_source: Sequence[int]
    is_comprehension: bool

    @property
    def shutdown_deferred(self) -> bool: ...

    def check_health(self) -> None: ...

    def shutdown(self) -> None: ...


class StageClientBase:
    """Runtime nominal base for stage clients.

    Keeping the runtime base separate from the protocol avoids Protocol-related
    MRO interference with concrete client super() calls.
    """

    @property
    def shutdown_deferred(self) -> bool:
        """Whether ``shutdown()`` returned normally before everything was released."""
        return False


class StagePoolClient(StageClient, Protocol):
    """Common pool-facing client surface shared by every stage backend."""

    async def abort_requests_async(self, request_ids: list[str]) -> None: ...

    async def collective_rpc_async(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any: ...


class StagePoolLLMClient(StagePoolClient, Protocol):
    """Pool-facing API for LLM-style stages."""

    core_engines: list[bytes]

    async def call_utility_all_async(self, method: str, *args: Any) -> list[Any]: ...

    async def add_request_async(self, request: EngineCoreRequest) -> None: ...

    async def append_text_async(self, update: TextInputUpdate) -> None: ...
    async def get_output_async(self) -> EngineCoreOutputs: ...

    def set_engine_outputs(self, engine_outputs: EngineCoreOutput) -> None: ...

    def get_kv_sender_info(
        self,
        *,
        base_port: int = ...,
        kv_transfer_port_offset: int = ...,
    ) -> dict[str, Any] | None: ...

    def get_payload_sender_info(self) -> dict[str, Any] | None: ...


class DiffusionSubmitKwargs(TypedDict, total=False):
    """Kwargs the orchestrator passes to `StagePoolDiffusionClient.add_request_async`."""

    kv_sender_info: dict[int, dict[str, Any]] | None
    kv_transfer_params: dict[str, Any] | None
    payload_sender_info: PayloadSenderInfo | None


class StagePoolDiffusionClient(StagePoolClient, Protocol):
    """Pool-facing API for diffusion stages."""

    async def add_request_async(
        self,
        request_id: str,
        prompt: OmniPromptType,
        sampling_params: OmniDiffusionSamplingParams,
        kv_sender_info: dict[int, dict[str, Any]] | None = None,
        kv_transfer_params: dict[str, Any] | None = None,
        payload_sender_info: PayloadSenderInfo | None = None,
    ) -> None: ...

    def get_diffusion_output_nowait(self) -> OmniRequestOutput | None: ...

    async def submit_interaction_async(
        self,
        request_id: str,
        interaction: OmniInteractionPrompt,
        timeout: float | None = None,
    ) -> Any: ...

    async def get_dit_load_async(self, *, timeout_s: float = 0.05) -> tuple[int, int, list[str], list[str]] | None: ...
