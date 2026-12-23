# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Composing ECConnector that publishes to a same-GPU CUDA IPC slot with arbitrary EC fallback."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

from .engine import EncoderWork

if TYPE_CHECKING:
    from vllm.config import ECTransferConfig, VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import Request

FALLBACK_CONNECTOR_KEY = "_ipc_fallback_connector"
FALLBACK_MODULE_PATH_KEY = "_ipc_fallback_module_path"


def wrap_ec_transfer_config(transfer: ECTransferConfig) -> ECTransferConfig:
    """Wrap *transfer* with ``EncoderIPCConnector`` while preserving its fallback EC backend."""
    if transfer.ec_connector == "EncoderIPCConnector":
        return transfer
    extra = dict(transfer.ec_connector_extra_config)
    extra[FALLBACK_CONNECTOR_KEY] = transfer.ec_connector or "ECExampleConnector"
    if transfer.ec_connector_module_path is not None:
        extra[FALLBACK_MODULE_PATH_KEY] = transfer.ec_connector_module_path
    wrapped = copy.copy(transfer)
    wrapped.ec_connector = "EncoderIPCConnector"
    wrapped.ec_connector_module_path = EncoderIPCConnector.__module__
    wrapped.ec_connector_extra_config = extra
    return wrapped


class EncoderIPCConnector(ECConnectorBase):
    """Publish scheduled encoder outputs to a peer CUDA IPC slot, falling back to any ``ECConnectorBase``.

    This adapter is instantiated internally by independent encoder engines via
    ``wrap_ec_transfer_config()`` and wired to the in-process ``pending_by_key``
    table owned by ``run_encoder_step()``. It delegates all non-IPC operations
    and oversized/cross-device transfers to the wrapped fallback connector.
    """

    pending_by_key: dict[str, EncoderWork] | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: ECConnectorRole,
    ) -> None:
        super().__init__(vllm_config=vllm_config, role=role)
        self.pending_by_key = None
        transfer = vllm_config.ec_transfer_config
        assert transfer is not None
        extra = dict(transfer.ec_connector_extra_config)
        raw_connector = transfer.ec_connector
        fallback_name = extra.pop(
            FALLBACK_CONNECTOR_KEY,
            raw_connector if raw_connector and raw_connector != "EncoderIPCConnector" else "ECExampleConnector",
        )
        default_module = transfer.ec_connector_module_path if raw_connector != "EncoderIPCConnector" else None
        fallback_module = extra.pop(FALLBACK_MODULE_PATH_KEY, default_module)
        if fallback_name == "EncoderIPCConnector":
            raise ValueError("EncoderIPCConnector cannot wrap itself as fallback")
        fallback_transfer = copy.copy(transfer)
        fallback_transfer.ec_connector = fallback_name
        fallback_transfer.ec_connector_module_path = fallback_module
        fallback_transfer.ec_connector_extra_config = extra
        fallback_config = copy.copy(vllm_config)
        fallback_config.ec_transfer_config = fallback_transfer
        self._fallback = ECConnectorFactory.create_connector(fallback_config, role)

    def __getattr__(self, name: str) -> Any:
        if name == "_fallback":
            raise AttributeError(name)
        return getattr(self._fallback, name)

    @property
    def fallback(self) -> ECConnectorBase:
        return self._fallback

    def shutdown(self) -> None:
        self._fallback.shutdown()

    def reset(self) -> None:
        cast(Any, self._fallback).reset()

    def bind_connector_metadata(self, connector_metadata: ECConnectorMetadata) -> None:
        super().bind_connector_metadata(connector_metadata)
        self._fallback.bind_connector_metadata(connector_metadata)

    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        self._fallback.clear_connector_metadata()

    def register_caches(self, ec_caches: dict[str, torch.Tensor]) -> None:
        self._fallback.register_caches(ec_caches)

    def start_load_caches(self, encoder_cache: dict[str, torch.Tensor], **kwargs: Any) -> None:
        self._fallback.start_load_caches(encoder_cache, **kwargs)

    def save_caches(self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs: Any) -> None:
        work = self.pending_by_key.get(mm_hash) if self.pending_by_key is not None else None
        if work is None:
            self._fallback.save_caches(encoder_cache, mm_hash, **kwargs)
            return
        if work.descriptor is None or work.descriptor[0] is None:
            return
        packed = encoder_cache[mm_hash]
        buffer = work.slot.buffer if work.slot is not None else None
        try:
            if buffer is None or packed.nbytes > buffer.numel() or packed.device != buffer.device:
                self._fallback.save_caches(encoder_cache, mm_hash, **kwargs)
                return
            buffer[: packed.nbytes].view(packed.dtype).view_as(packed).copy_(packed)
        except Exception as exc:  # noqa: BLE001
            work.error = f"Failed to publish encoder embeddings: {exc or type(exc).__name__}"
            return
        location = {"dtype": str(packed.dtype).removeprefix("torch."), "shape": tuple(packed.shape)}
        work.descriptor = (location, *work.descriptor[1:])

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        return self._fallback.get_finished(finished_req_ids)

    def build_connector_worker_meta(self) -> Any:
        return cast(Any, self._fallback).build_connector_worker_meta()

    def get_ec_connector_stats(self) -> Any:
        return cast(Any, self._fallback).get_ec_connector_stats()

    def take_events(self) -> Iterable[Any]:
        return cast(Any, self._fallback).take_events()

    def on_new_request(self, request: Request) -> None:
        cast(Any, self._fallback).on_new_request(request)

    def bind_encoder_cache_query(self, query: Callable[[Request, int], int | None]) -> None:
        cast(Any, self._fallback).bind_encoder_cache_query(query)

    def has_cache_item(self, identifier: str) -> bool:
        return self._fallback.has_cache_item(identifier)

    def ensure_cache_available(self, request: Request, num_computed_tokens: int) -> bool:
        return self._fallback.ensure_cache_available(request, num_computed_tokens)

    def requires_encoder_cache_readmission(self, request: Request, input_id: int) -> bool:
        return cast(Any, self._fallback).requires_encoder_cache_readmission(request, input_id)

    def start_save_caches(self, **kwargs: Any) -> None:
        cast(Any, self._fallback).start_save_caches(**kwargs)

    def start_worker_services(self) -> None:
        cast(Any, self._fallback).start_worker_services()

    def take_unavailable_requests(self) -> set[str]:
        return cast(Any, self._fallback).take_unavailable_requests()

    def update_state_after_free(self, request: Request, index: int) -> None:
        cast(Any, self._fallback).update_state_after_free(request, index)

    def update_state_after_alloc(self, request: Request, index: int) -> None:
        self._fallback.update_state_after_alloc(request, index)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> ECConnectorMetadata:
        return self._fallback.build_connector_meta(scheduler_output)

    def update_connector_output(self, connector_output: ECConnectorOutput) -> None:
        self._fallback.update_connector_output(connector_output)

    def request_finished(self, request: Request) -> tuple[bool, dict[str, Any] | None]:
        return self._fallback.request_finished(request)

    def has_pending_push_work(self) -> bool:
        return cast(Any, self._fallback).has_pending_push_work()
