# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-independent exact caching of small conditioning projections."""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn.modules import module as module_hooks


class ExactProjectionCache:
    """Bounded, exact memoization for deterministic conditioning projections.

    Models call :meth:`prepare` once for an immutable conditioning tensor, then
    :meth:`project` for each leaf projection using a stable, model-defined name.
    The supplied computation must depend only on that tensor, the projection's
    parameters/buffers and fixed preprocessing. Include all request conditioning
    in the tensor; timestep alone is insufficient for prompt/guidance-dependent
    projections. Outputs returned on cache hits must be treated as read-only.

    The original projection computes misses, preserving its quantization, LoRA
    and TP behavior. Parameter/buffer versions guard reuse, and TP ranks vote
    before skipping collectives. Call :meth:`clear` for adapter/configuration
    changes or model moves. Gradient-enabled and compiled execution bypass reuse.
    A caller that already knows the conditioning values exactly passes them to
    :meth:`prepare` instead of paying a device-to-host hash of the embedding.

    Each cache belongs to one model instance executing forwards serially. It
    retains a bounded subset across requests, so it is independent of the
    request-scoped approximate cache backends. It does not offload weights or
    suppress block prefetch. Models may supply validated precomputed results by
    overriding :meth:`_lookup_precomputed`; artifact loading stays model-owned.
    """

    def __init__(self, *, max_bytes: int = 256 * 1024**2) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Projection cache budget must be a nonnegative byte count")
        self.max_bytes = max_bytes
        self._entries: dict[tuple[Any, str, tuple[Any, ...]], tuple[Any, torch.Tensor, int]] = {}
        self._bytes = 0
        self._input: weakref.ReferenceType[torch.Tensor] | None = None
        self._key: Any | None = None
        self._tp_projection_votes: dict[tuple[str, int], torch.Tensor | None] = {}
        self.hits = self.misses = 0

    def clear(self) -> None:
        self._entries.clear()
        self._bytes = 0
        self._input = None
        self._key = None
        self._tp_projection_votes.clear()

    def prepare(
        self,
        embedding: torch.Tensor,
        *,
        key: Any | None = None,
        digest: str | None = None,
    ) -> None:
        """Start one request or denoising step for ``embedding``.

        ``key`` identifies the conditioning values for a caller that derived
        them on the host, including a precomputed digest. Passing it skips
        hashing the tensor, which would copy it to the host and synchronize the
        device inside a step. It must change whenever ``embedding`` would.
        ``digest`` is the spelling #11790 introduced for a precomputed digest
        and stays accepted for callers that already hold one.
        """
        if key is None:
            key = digest
        self._input = None
        self._key = None
        self._tp_projection_votes.clear()
        if not self.max_bytes or torch.is_grad_enabled() or torch.compiler.is_compiling():
            return
        self._key = key if key is not None else tensor_digest(embedding)
        self._input = weakref.ref(embedding)

    @staticmethod
    def _numerical_settings(device_type: str) -> tuple[Any, ...]:
        # A projection may enter its own autocast context after prepare().
        return (
            torch.get_float32_matmul_precision(),
            torch.is_autocast_enabled(device_type),
            torch.get_autocast_dtype(device_type),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        )

    @staticmethod
    def _has_forward_hooks(module: nn.Module) -> bool:
        # Match nn.Module's global hooks as well as hooks on wrapped linears.
        return bool(
            module_hooks._global_forward_pre_hooks
            or module_hooks._global_forward_hooks
            or any(child._forward_pre_hooks or child._forward_hooks for child in module.modules())
        )

    @staticmethod
    def _signature(module: nn.Module) -> tuple[Any, ...]:
        # A replaced or restored storage conservatively causes a miss. The
        # containing block's offload hooks still run before this method.
        tensors = [*module.named_parameters(), *module.named_buffers()]
        # vLLM LoRA stores these tensors outside registered buffers. Its
        # suspend/resume mask can change without changing the base weights.
        for field in ("lora_a_stacked", "lora_b_stacked"):
            tensors.extend((f"{field}.{i}", value) for i, value in enumerate(getattr(module, field, ())))
        return (
            id(module),
            id(getattr(module, "quant_method", None)),
            getattr(module, "_diffusion_lora_active_slices", None),
            *(
                (name, id(value), value.data_ptr(), value._version, tuple(value.shape), value.dtype, value.device)
                for name, value in tensors
            ),
        )

    def _read_signature(self, module: nn.Module) -> tuple[Any, ...] | None:
        try:
            if not self._has_forward_hooks(module):
                return self._signature(module)
        except RuntimeError:
            return None
        return None

    def prepare_tp_projection_votes(
        self,
        embedding: torch.Tensor,
        projections: Sequence[tuple[str, nn.Module]],
        *,
        allowed: bool,
    ) -> None:
        """Agree once for projections whose weights and math settings stay fixed through the forward.

        Every TP rank supplies the same projection order. A rank with mutable
        state votes to retain live per-projection agreement for the whole batch.
        """
        self._tp_projection_votes.clear()
        if self._key is None or self._input is None or self._input() is not embedding or not projections:
            return
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

        world_size = get_tensor_model_parallel_world_size()
        if world_size == 1:
            return
        settings = self._numerical_settings(embedding.device.type)
        local_hits = []
        for name, module in projections:
            cached = self._entries.get((self._key, name, settings)) if allowed else None
            local_hits.append(cached[1] if cached is not None and self._read_signature(module) == cached[0] else None)
        votes = torch.tensor(
            [int(allowed), *(int(value is not None) for value in local_hits)],
            device=embedding.device,
            dtype=torch.int32,
        )
        agreement = get_tp_group().all_reduce(votes).tolist()
        if agreement[0] == world_size:
            self._tp_projection_votes = {
                (name, id(module)): value if total == world_size else None
                for (name, module), value, total in zip(projections, local_hits, agreement[1:], strict=True)
            }

    def project(
        self,
        name: str,
        module: nn.Module,
        embedding: torch.Tensor,
        compute: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        if (
            torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or self._key is None
            or self._input is None
            or self._input() is not embedding
        ):
            return compute()
        vote_key = name, id(module)
        agreed_hit = self._tp_projection_votes.get(vote_key)
        if agreed_hit is not None:
            self.hits += 1
            return agreed_hit
        key = self._key, name, self._numerical_settings(embedding.device.type)
        signature = self._read_signature(module)
        cached = self._entries.get(key)
        hit = signature is not None and cached is not None and cached[0] == signature
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

        world_size = get_tensor_model_parallel_world_size()
        if world_size > 1:
            if vote_key in self._tp_projection_votes:
                hit = False
            else:
                vote = torch.tensor([int(hit)], device=embedding.device, dtype=torch.int32)
                hit = int(get_tp_group().all_reduce(vote).item()) == world_size
        if hit:
            assert cached is not None
            self.hits += 1
            return cached[1]
        self.misses += 1
        value = (
            self._lookup_precomputed(name, embedding, signature) if world_size == 1 and signature is not None else None
        )
        if value is None:
            value = compute()
        self._store(key, signature, value)
        return value

    def _store(
        self,
        key: tuple[Any, str, tuple[Any, ...]],
        signature: tuple[Any, ...] | None,
        value: torch.Tensor,
    ) -> None:
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._bytes -= previous[2]
        size = value.numel() * value.element_size()
        if signature is not None and self._bytes + size <= self.max_bytes:
            # Retain a reusable subset when a long denoising schedule exceeds
            # the budget. LRU would evict every entry before the next request
            # reaches it, producing zero hits for a repeated cyclic schedule.
            # Own the cached storage even if a provider returns workspace views.
            self._entries[key] = (signature, value.detach().clone(), size)
            self._bytes += size

    def _lookup_precomputed(self, name: str, embedding: torch.Tensor, signature: Any) -> torch.Tensor | None:
        """Return a validated TP1 projection, or None to execute the original.

        Called only on runtime-cache misses with a usable weight signature.
        Implementations must also validate inputs, numerical settings, artifact
        compatibility and any state not represented in the module signature.
        """
        return None


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def tensor_digest(tensor: torch.Tensor) -> str:
    """Hash dtype, shape and actual bytes, including BF16, without widening."""
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(canonical_json([str(value.dtype), list(value.shape)]).encode())
    digest.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()
