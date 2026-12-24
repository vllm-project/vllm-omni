# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generic stateless E-PD spec, client, and dynamic producer factory for SupportsMultiModal models."""

from __future__ import annotations

import inspect
import math
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch.utils._pytree import tree_map_only

from .client import (
    EncoderClient,
    parse_encoder_rpc_timeout,
    validate_encoder_config,
    validate_encoder_endpoints,
)
from .prefetch import ExternalMMFeaturePrefetcher
from .server import EncoderProducerMixin, EncoderWork
from .transport import (
    DICT_IPC_SUFFIX,
    IPC_BUFFER_BYTES,
    IpcInputs,
    prepare_dict_ipc,
    unpack_dict_ipc,
)

_DEFAULT_TOKEN_BUDGET = 32768
_DEFAULT_GPU_MEMORY_UTILIZATION = 0.08
_DEFAULT_PREFETCH_BATCH_TOKENS = 3584
_DEFAULT_DEFER_SECONDS = 0.080


@dataclass(frozen=True)
class ExternalEncoderSpec:
    """Declarative specification for offloading a stateless ``SupportsMultiModal`` model's encoders.

    Models using standard vLLM ``Request.mm_features`` only need to declare an
    instance of this spec (or omit it to use defaults) and skip instantiating
    their encoder towers when ``uses_external_encoder(vllm_config)`` is true.
    """

    model_arch: str | None = None
    model_stage: str | None = None
    module: str = "vllm_omni.distributed.ec_transfer.server"
    weight_prefixes: tuple[str, ...] = ()
    cpu_metadata_keys: tuple[str, ...] = ()
    ipc_tensor_keys: dict[str, tuple[str, ...]] | None = None
    modality_kwargs: dict[str, tuple[str, ...]] | None = None
    ipc_buffer_bytes: int = IPC_BUFFER_BYTES
    default_token_budget: int = _DEFAULT_TOKEN_BUDGET
    default_gpu_memory_utilization: float = _DEFAULT_GPU_MEMORY_UTILIZATION
    default_prefetch_batch_tokens: int = _DEFAULT_PREFETCH_BATCH_TOKENS
    default_defer_seconds: float = _DEFAULT_DEFER_SECONDS
    limit_mm_per_prompt: dict[str, int] | None = None
    enforce_eager: bool = True


def parse_external_encoder_settings(vllm_config: Any) -> tuple[dict[str, Any] | None, tuple[str, ...]]:
    """Parse and validate ``duplex_encoder_config`` and ``duplex_encoder_endpoints``."""
    options = getattr(vllm_config, "additional_config", None) or {}
    encoder_config = options.get("duplex_encoder_config")
    endpoints = options.get("duplex_encoder_endpoints")
    if encoder_config is not None:
        tp_size = getattr(getattr(vllm_config, "parallel_config", None), "tensor_parallel_size", 1)
        if endpoints is not None or tp_size != 1:
            raise ValueError("duplex_encoder_config requires a single-rank Thinker without duplex_encoder_endpoints")
        validate_encoder_config(encoder_config)
    encoder_endpoints = validate_encoder_endpoints(endpoints) if endpoints is not None else ()
    return encoder_config, encoder_endpoints


def uses_external_encoder(vllm_config: Any, *, encoder_only: bool = False) -> bool:
    """Return True when *vllm_config* enables an external encoder for this consumer stage."""
    if encoder_only:
        return False
    encoder_config, encoder_endpoints = parse_external_encoder_settings(vllm_config)
    enabled = encoder_config is not None or bool(encoder_endpoints)
    if enabled:
        from vllm_omni.platforms import current_omni_platform

        if not current_omni_platform.is_cuda():
            raise ValueError("An independent encoder engine requires a CUDA consumer stage")
    return enabled


def resolve_external_encoder_spec(model_or_cls: Any, model_stage: str | None = None) -> ExternalEncoderSpec:
    """Resolve a model's declarative ``ExternalEncoderSpec`` (falling back to defaults)."""
    getter = getattr(model_or_cls, "get_external_encoder_spec", None)
    if callable(getter):
        spec = getter(model_stage)
        if spec is not None:
            return spec
    spec = getattr(model_or_cls, "external_encoder_spec", None)
    if isinstance(spec, ExternalEncoderSpec):
        return spec
    inner = getattr(model_or_cls, "model", None)
    if inner is not None and inner is not model_or_cls:
        return resolve_external_encoder_spec(inner, model_stage)
    return ExternalEncoderSpec(model_stage=model_stage)


def _parse_defer_seconds(additional_config: Mapping[str, Any] | None, default: float) -> float:
    raw = (additional_config or {}).get("duplex_encoder_defer_seconds", default)
    if type(raw) not in (int, float) or not math.isfinite(raw) or raw < 0:
        raise ValueError("duplex_encoder_defer_seconds must be a finite non-negative number")
    return float(raw)


def _managed_encoder_options(
    vllm_config: Any,
    config: Mapping[str, Any],
    spec: ExternalEncoderSpec,
) -> dict[str, Any]:
    options = dict(config)
    if "max_num_batched_tokens" not in options:
        sched = getattr(vllm_config, "scheduler_config", None)
        options["max_num_batched_tokens"] = max(
            spec.default_token_budget,
            int(getattr(sched, "max_num_batched_tokens", spec.default_token_budget)),
        )
    if "gpu_memory_utilization" not in options:
        options["gpu_memory_utilization"] = spec.default_gpu_memory_utilization
    if spec.module == "vllm_omni.distributed.ec_transfer.server":
        if spec.model_arch is not None:
            options.setdefault("target_arch", spec.model_arch)
        if spec.model_stage is not None:
            options.setdefault("model_stage", spec.model_stage)
    return options


class _DictIpcPreparers(Mapping[str, Callable[[Any], IpcInputs]]):
    """Build dict-tensor CUDA IPC preparers on demand for every modality."""

    def __init__(self, tensor_keys: Mapping[str, tuple[str, ...]] | None = None) -> None:
        self._tensor_keys = None if tensor_keys is None else dict(tensor_keys)

    def __getitem__(self, operation: str) -> Callable[[Any], IpcInputs]:
        if self._tensor_keys is None:
            return partial(prepare_dict_ipc, operation)
        if operation not in self._tensor_keys:
            raise KeyError(operation)
        return partial(prepare_dict_ipc, operation, tensor_keys=self._tensor_keys[operation])

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensor_keys or ())

    def __len__(self) -> int:
        return len(self._tensor_keys or ())


class StatelessEncoderClient:
    """Generic consumer adapter bridging any stateless ``SupportsMultiModal`` model to ``EncoderClient``."""

    def __init__(
        self,
        vllm_config: Any,
        spec: ExternalEncoderSpec,
        *,
        device: torch.device | str,
        encoder_config: dict[str, Any] | None = None,
        encoder_endpoints: tuple[str, ...] | None = None,
    ) -> None:
        if encoder_config is None and encoder_endpoints is None:
            encoder_config, encoder_endpoints = parse_external_encoder_settings(vllm_config)
        else:
            encoder_endpoints = encoder_endpoints or ()
        self.spec = spec
        self.device = torch.device(device)
        extra = getattr(vllm_config, "additional_config", None) or {}
        timeout_s = parse_encoder_rpc_timeout(extra)
        self.input_defer_seconds = _parse_defer_seconds(extra, spec.default_defer_seconds)
        tp_group = None
        if getattr(getattr(vllm_config, "parallel_config", None), "tensor_parallel_size", 1) > 1:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
        enable_prefetch = tp_group is None and bool(extra.get("duplex_encoder_prefetch", True))
        self.prefetcher: ExternalMMFeaturePrefetcher | None = None
        with ExitStack() as resources:
            self._client = EncoderClient(
                vllm_config.model_config,
                encoder_endpoints,
                module=spec.module,
                options={} if encoder_endpoints else _managed_encoder_options(vllm_config, encoder_config or {}, spec),
                device=self.device,
                timeout_s=timeout_s,
                background=enable_prefetch,
                tp_group=tp_group,
                ipc_preparers=_DictIpcPreparers(spec.ipc_tensor_keys),
                ipc_buffer_bytes=spec.ipc_buffer_bytes,
            )
            resources.callback(self._client.close)
            if enable_prefetch and self._client.early:
                max_batch_tokens = int(
                    extra.get("duplex_encoder_prefetch_batch_tokens", spec.default_prefetch_batch_tokens)
                )
                self.prefetcher = ExternalMMFeaturePrefetcher(
                    lambda modality, kwargs, num_tokens=None: self.encode_mm_inputs(
                        modality, kwargs, num_tokens=num_tokens, early=True
                    ),
                    self.device,
                    max_tokens_per_batch=max_batch_tokens,
                    thread_name_prefix="ec-mm-prefetch",
                    pass_num_tokens=True,
                )
                resources.callback(self.prefetcher.close)
            # Interrupt blocked RPCs before joining prefetch threads and freeing IPC buffers.
            resources.callback(self._client.interrupt)
            self._finalize = weakref.finalize(self, resources.pop_all().close)

    def close(self) -> None:
        self._finalize()

    def early_request_prefetch(self, request: Any) -> None:
        if self.prefetcher is not None:
            self.prefetcher.prefetch_request(request)

    def request_input_ready(self, request: Any) -> bool:
        return True if self.prefetcher is None else self.prefetcher.is_request_ready(request)

    def encode_mm_inputs(
        self,
        modality: str,
        mm_kwargs: dict[str, Any],
        *,
        num_tokens: int | None = None,
        early: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        cpu_kwargs = tree_map_only(
            torch.Tensor,
            lambda t: t.detach().cpu() if t.device.type != "cpu" else t,
            mm_kwargs,
        )
        outputs = self._client.call_stateless(modality, (cpu_kwargs, num_tokens), early=early)
        return tuple(outputs)

    def embed_multimodal(self, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        if not kwargs:
            return ()
        modality_kwargs = self.spec.modality_kwargs
        if not modality_kwargs:
            return self.encode_mm_inputs("multimodal", dict(kwargs))
        key_to_modality: dict[str, str] = {}
        for modality, keys in modality_kwargs.items():
            for key in keys:
                key_to_modality.setdefault(key, modality)
        outputs: tuple[torch.Tensor, ...] = ()
        seen: set[str] = set()
        for key in kwargs:
            resolved = key_to_modality.get(key)
            if resolved is None or resolved in seen:
                continue
            seen.add(resolved)
            sub = {k: kwargs[k] for k in modality_kwargs[resolved] if k in kwargs}
            if sub:
                outputs += self.encode_mm_inputs(resolved, sub)
        return outputs


def make_generic_encoder_producer(target_cls: type[Any], spec: ExternalEncoderSpec) -> type[Any]:
    """Create a V1 encoder-only producer subclass wrapping *target_cls* via ``EncoderProducerMixin``."""
    accepts_encoder_only = "encoder_only" in inspect.signature(getattr(target_cls, "__init__")).parameters
    cpu_metadata_keys = frozenset(spec.cpu_metadata_keys)
    weight_prefixes = spec.weight_prefixes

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
            if work.operation.endswith(DICT_IPC_SUFFIX) and work.slot is not None:
                work.operation, work.payload, extra = unpack_dict_ipc(work.operation, work.payload, work.slot.buffer)
                if extra and isinstance(extra[0], int):
                    num_tokens = extra[0]
            elif (
                isinstance(work.payload, (tuple, list)) and len(work.payload) == 2 and isinstance(work.payload[0], dict)
            ):
                work.payload, raw_tokens = work.payload
                if isinstance(raw_tokens, int):
                    num_tokens = raw_tokens
            if not isinstance(work.payload, dict):
                raise ValueError(f"Expected mapping payload for encoder operation {work.operation!r}")
            rows = num_tokens if num_tokens is not None and num_tokens > 0 else 1
            modality = "audio" if work.operation == "audio" else "image"
            return work.request(index, modality, rows, budget)

        def dispatch_encoder_work(self, operation: str, payload: dict[str, Any]):
            device = self._encoder_device
            inputs: dict[str, Any] = {}
            for key, value in payload.items():
                if key in cpu_metadata_keys:
                    inputs[key] = value
                else:
                    inputs[key] = tree_map_only(
                        torch.Tensor,
                        lambda t, dev=device: t if t.device == dev else t.to(dev, non_blocking=True),
                        value,
                    )
            return target_cls.embed_multimodal(self, **inputs)

        def load_weights(self, weights):
            if weight_prefixes:
                weights = ((name, weight) for name, weight in weights if name.startswith(weight_prefixes))
            return super().load_weights(weights)

    GenericEncoderProducer.__name__ = f"{target_cls.__name__}DuplexEncoder"
    GenericEncoderProducer.__qualname__ = GenericEncoderProducer.__name__
    return GenericEncoderProducer
