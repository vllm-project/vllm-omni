# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generic stateless E-PD spec, client, and dynamic producer factory for SupportsMultiModal models."""

from __future__ import annotations

import inspect
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch.utils._pytree import tree_map_only

from .client import (
    EncoderClient,
    parse_encoder_int,
    parse_encoder_number,
    parse_encoder_rpc_timeout,
    parse_external_encoder_settings,
    resolve_tp_group,
)
from .prefetch import ExternalMMFeaturePrefetcher
from .server import EncoderProducerMixin, EncoderWork
from .transport import IPC_BUFFER_BYTES, IpcInputs, detach_shared_storage, mapped_tensors

_SERVER_MODULE = "vllm_omni.distributed.ec_transfer.server"
_DICT_IPC_SUFFIX = "__dict_ipc"
_AUTO_IPC_MIN_BYTES = 64 * 1024
_DEFAULT_TOKEN_BUDGET = 32768
_DEFAULT_GPU_MEMORY_UTILIZATION = 0.08
_DEFAULT_PREFETCH_BATCH_TOKENS = 2048
_DEFAULT_DEFER_SECONDS = 0.080

__all__ = [
    "ExternalEncoderSpec",
    "StatelessEncoderClient",
    "make_generic_encoder_producer",
    "prepare_dict_ipc",
    "resolve_external_encoder_spec",
    "unpack_dict_ipc",
]


@dataclass(frozen=True)
class ExternalEncoderSpec:
    """Declarative specification for offloading a stateless ``SupportsMultiModal`` model's encoders."""

    model_arch: str | None = None
    model_stage: str | None = None
    weight_prefixes: tuple[str, ...] = ()
    cpu_metadata_keys: tuple[str, ...] = ()
    ipc_tensor_keys: tuple[str, ...] = ()
    ipc_buffer_bytes: int = IPC_BUFFER_BYTES
    default_prefetch_batch_tokens: int = _DEFAULT_PREFETCH_BATCH_TOKENS
    limit_mm_per_prompt: dict[str, int] | None = None


def resolve_external_encoder_spec(model_or_cls: Any, model_stage: str | None = None) -> ExternalEncoderSpec:
    """Resolve a model's declarative ``ExternalEncoderSpec`` (falling back to defaults)."""
    for target in (model_or_cls, getattr(model_or_cls, "model", None)):
        if target is None:
            continue
        getter = getattr(target, "get_external_encoder_spec", None)
        if callable(getter):
            spec = getter(model_stage)
            if spec is not None:
                return spec
        spec = getattr(target, "external_encoder_spec", None)
        if isinstance(spec, ExternalEncoderSpec):
            return spec
    return ExternalEncoderSpec(model_stage=model_stage)


def prepare_dict_ipc(
    operation: str,
    payload: Any,
    *,
    tensor_keys: Sequence[str] = (),
    min_bytes: int = _AUTO_IPC_MIN_BYTES,
) -> IpcInputs | None:
    """Stage CPU tensors from a mapping (or ``(mapping, *extra)``) into a CUDA IPC slot."""
    extra: tuple[Any, ...] = ()
    mapping = payload
    if isinstance(payload, (tuple, list)) and payload and isinstance(payload[0], dict):
        mapping, extra = payload[0], tuple(payload[1:])
    if not isinstance(mapping, dict):
        return None
    if tensor_keys:
        candidates = [
            (k, val)
            for k in tensor_keys
            if isinstance((val := mapping.get(k)), torch.Tensor) and val.device.type == "cpu"
        ]
    else:
        candidates = [
            (k, val)
            for k, val in mapping.items()
            if isinstance(val, torch.Tensor) and val.device.type == "cpu" and val.nbytes >= min_bytes
        ]
    if not candidates:
        return None
    target_dtype = candidates[0][1].dtype if tensor_keys else max(candidates, key=lambda item: item[1].nbytes)[1].dtype
    selected = [(k, t) for k, t in candidates if t.dtype == target_dtype]
    key_order = tuple(mapping)
    staged_keys = tuple(k for k, _ in selected)
    staged_set = set(staged_keys)
    rest = {k: v for k, v in mapping.items() if k not in staged_set}
    return IpcInputs(f"{operation}{_DICT_IPC_SUFFIX}", [t for _, t in selected], (key_order, staged_keys, rest, *extra))


def unpack_dict_ipc(
    operation: str,
    descriptor: tuple[Any, ...],
    buffer: torch.Tensor,
) -> tuple[str, dict[str, Any], tuple[Any, ...]]:
    """Reconstruct a mapping staged by ``prepare_dict_ipc()`` from the mapped IPC buffer."""
    base_op = operation.removesuffix(_DICT_IPC_SUFFIX)
    dtype, shapes, key_order, staged_keys, rest, *extra = descriptor
    staged = dict(zip(staged_keys, mapped_tensors(dtype, shapes, buffer), strict=True))
    restored = {key: staged[key] if key in staged else rest[key] for key in key_order}
    return base_op, restored, tuple(extra)


def _encode_mm_inputs_via_client(
    client: EncoderClient,
    modality: str,
    mm_kwargs: dict[str, Any],
    num_tokens: int | None = None,
    *,
    early: bool = False,
) -> tuple[torch.Tensor, ...]:
    cpu_kwargs = tree_map_only(
        torch.Tensor,
        lambda t: t.detach().cpu() if t.device.type != "cpu" else t,
        mm_kwargs,
    )
    return tuple(client.call_stateless(modality, (cpu_kwargs, num_tokens), early=early))


def _managed_encoder_options(
    vllm_config: Any,
    config: Mapping[str, Any],
    spec: ExternalEncoderSpec,
) -> dict[str, Any]:
    options = dict(config)
    if "max_num_batched_tokens" not in options:
        sched = getattr(vllm_config, "scheduler_config", None)
        options["max_num_batched_tokens"] = max(
            _DEFAULT_TOKEN_BUDGET,
            int(getattr(sched, "max_num_batched_tokens", _DEFAULT_TOKEN_BUDGET)),
        )
    options.setdefault("gpu_memory_utilization", _DEFAULT_GPU_MEMORY_UTILIZATION)
    if spec.model_arch is not None:
        options.setdefault("target_arch", spec.model_arch)
    if spec.model_stage is not None:
        options.setdefault("model_stage", spec.model_stage)
    return options


class StatelessEncoderClient:
    """Generic consumer adapter bridging a stateless ``SupportsMultiModal`` model to ``EncoderClient``."""

    def __init__(
        self,
        vllm_config: Any,
        spec: ExternalEncoderSpec,
        *,
        device: torch.device | str,
    ) -> None:
        encoder_config, encoder_endpoints = parse_external_encoder_settings(vllm_config)
        self.spec = spec
        self.device = torch.device(device)
        extra = getattr(vllm_config, "additional_config", None) or {}
        timeout_s = parse_encoder_rpc_timeout(extra)
        self.input_defer_seconds = parse_encoder_number(
            extra, "duplex_encoder_defer_seconds", _DEFAULT_DEFER_SECONDS, allow_zero=True
        )
        tp_group = resolve_tp_group(vllm_config)
        raw_prefetch = extra.get("duplex_encoder_prefetch", True)
        if not isinstance(raw_prefetch, bool):
            raise ValueError("duplex_encoder_prefetch must be a boolean")
        enable_prefetch = tp_group is None and raw_prefetch
        self.prefetcher: ExternalMMFeaturePrefetcher | None = None
        client = EncoderClient(
            vllm_config.model_config,
            encoder_endpoints,
            module=_SERVER_MODULE,
            options={} if encoder_endpoints else _managed_encoder_options(vllm_config, encoder_config or {}, spec),
            device=self.device,
            timeout_s=timeout_s,
            background=enable_prefetch,
            tp_group=tp_group,
            prepare_ipc=partial(prepare_dict_ipc, tensor_keys=spec.ipc_tensor_keys),
            ipc_buffer_bytes=spec.ipc_buffer_bytes,
        )
        self._client = client
        try:
            if enable_prefetch and client.early:
                max_batch_tokens = parse_encoder_int(
                    extra, "duplex_encoder_prefetch_batch_tokens", spec.default_prefetch_batch_tokens
                )
                scheduler = getattr(vllm_config, "scheduler_config", None)
                # Capture only the underlying client so the finalizer never retains ``self``.
                self.prefetcher = ExternalMMFeaturePrefetcher(
                    partial(_encode_mm_inputs_via_client, client, early=True),
                    self.device,
                    max_tokens_per_batch=max_batch_tokens,
                    max_retained_tokens=getattr(scheduler, "encoder_cache_size", None),
                )
                client.register_teardown(self.prefetcher.close)
        except Exception:
            client.close()
            raise
        self._finalize = weakref.finalize(self, client.close)

    def close(self) -> None:
        self._finalize()

    def early_request_prefetch(self, request: Any) -> None:
        if self.prefetcher is not None:
            self.prefetcher.prefetch_request(request)

    def request_input_ready(self, request: Any) -> bool:
        return True if self.prefetcher is None else self.prefetcher.is_request_ready(request)

    def release_request_features(self, request_id: str, mm_features: Sequence[Any], num_computed_tokens: int) -> None:
        if self.prefetcher is not None:
            self.prefetcher.release_request_features(request_id, mm_features, num_computed_tokens)

    def finish_requests(self, request_ids: set[str]) -> None:
        if self.prefetcher is not None:
            self.prefetcher.finish_requests(request_ids)

    def encode_mm_inputs(
        self,
        modality: str,
        mm_kwargs: dict[str, Any],
        *,
        num_tokens: int | None = None,
        early: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        return _encode_mm_inputs_via_client(self._client, modality, mm_kwargs, num_tokens=num_tokens, early=early)

    def embed_multimodal(self, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        if not kwargs:
            return ()
        return tuple(detach_shared_storage(tensor) for tensor in self.encode_mm_inputs("multimodal", dict(kwargs)))


def make_generic_encoder_producer(target_cls: type[Any], spec: ExternalEncoderSpec) -> type[Any]:
    """Create a V1 encoder-only producer subclass wrapping *target_cls* via ``EncoderProducerMixin``."""
    accepts_encoder_only = "encoder_only" in inspect.signature(getattr(target_cls, "__init__")).parameters
    cpu_metadata_keys = frozenset(spec.cpu_metadata_keys)
    weight_prefixes = spec.weight_prefixes
    allowed_modalities = tuple(m for m, limit in (spec.limit_mm_per_prompt or {}).items() if limit > 0)

    class GenericEncoderProducer(EncoderProducerMixin, target_cls):  # type: ignore[valid-type, misc]
        def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
            if accepts_encoder_only:
                super().__init__(vllm_config=vllm_config, prefix=prefix, encoder_only=True)
            else:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            self._encoder_device = torch.device(vllm_config.device_config.device)
            self._init_encoder_producer()

        @property
        def encoder_device(self) -> torch.device:
            return self._encoder_device

        def encoder_capabilities(self) -> dict[str, Any]:
            return {"model_arch": target_cls.__name__}

        def prepare_request(self, work: EncoderWork, index: int, budget: int):
            num_tokens: int | None = None
            if work.operation.endswith(_DICT_IPC_SUFFIX) and work.slot is not None:
                work.operation, work.payload, extra = unpack_dict_ipc(work.operation, work.payload, work.slot.buffer)
                if extra and type(extra[0]) is int:
                    num_tokens = extra[0]
            elif (
                isinstance(work.payload, (tuple, list)) and len(work.payload) == 2 and isinstance(work.payload[0], dict)
            ):
                work.payload, raw_tokens = work.payload
                if type(raw_tokens) is int:
                    num_tokens = raw_tokens
            if not isinstance(work.payload, dict):
                raise ValueError(f"Expected mapping payload for encoder operation {work.operation!r}")
            if num_tokens is None or num_tokens <= 0:
                num_tokens = 1 if work.exclusive else budget
                work.exclusive = True
            preferred = "audio" if work.operation == "audio" else "image"
            if not allowed_modalities:
                modality = preferred
            elif work.operation in allowed_modalities:
                modality = work.operation
            elif preferred in allowed_modalities:
                modality = preferred
            else:
                modality = allowed_modalities[0]
            return work.request(index, modality, num_tokens, budget)

        def dispatch_encoder_work(self, operation: str, payload: dict[str, Any]):
            device = self._encoder_device

            def _to_device(tensor: torch.Tensor) -> torch.Tensor:
                return tensor if tensor.device == device else tensor.to(device, non_blocking=True)

            inputs: dict[str, Any] = {}
            for key, value in payload.items():
                if key in cpu_metadata_keys:
                    inputs[key] = value
                else:
                    inputs[key] = tree_map_only(torch.Tensor, _to_device, value)
            outputs = target_cls.embed_multimodal(self, **inputs)
            if outputs is None:
                return ()
            if isinstance(outputs, torch.Tensor):
                return outputs.unbind(0) if outputs.ndim == 3 else (outputs,)
            return outputs

        def load_weights(self, weights):
            if weight_prefixes:
                weights = ((name, weight) for name, weight in weights if name.startswith(weight_prefixes))
            return super().load_weights(weights)

    GenericEncoderProducer.__name__ = f"{target_cls.__name__}DuplexEncoder"
    GenericEncoderProducer.__qualname__ = GenericEncoderProducer.__name__
    return GenericEncoderProducer
