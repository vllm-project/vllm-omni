# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-independent exact caching of small conditioning projections."""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Callable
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
        self._step_entries: dict[
            Any,
            dict[tuple[str, tuple[Any, ...]], tuple[weakref.ref[nn.Module], tuple[Any, ...], torch.Tensor]],
        ] = {}
        self._active_step: (
            dict[tuple[str, tuple[Any, ...]], tuple[weakref.ref[nn.Module], tuple[Any, ...], torch.Tensor]] | None
        ) = None
        self._active_step_world_size = 0
        self._bytes = 0
        self._input: weakref.ReferenceType[torch.Tensor] | None = None
        self._key: Any | None = None
        self.hits = self.misses = 0

    def clear(self) -> None:
        self._entries.clear()
        self._step_entries.clear()
        self._active_step = None
        self._active_step_world_size = 0
        self._bytes = 0
        self._input = None
        self._key = None

    @staticmethod
    def _step_keyset_words(
        step_key: Any,
        step_map: dict[tuple[str, tuple[Any, ...]], tuple[weakref.ref[nn.Module], tuple[Any, ...], torch.Tensor]],
    ) -> tuple[int, int, int, int]:
        # Encode the step cache key and sorted (name, settings) keyset into
        # four non-zero 30-bit words so every TP rank verifies exact keyset parity.
        canonical_keys = [
            [
                name,
                [item if isinstance(item, (bool, int, float, str, type(None))) else str(item) for item in settings],
            ]
            for name, settings in sorted(step_map, key=lambda item: (item[0], tuple(str(x) for x in item[1])))
        ]
        digest = hashlib.sha256(canonical_json([str(step_key), canonical_keys]).encode()).digest()
        return tuple((int.from_bytes(digest[i : i + 4], "little") & 0x3FFFFFFF) or 1 for i in range(0, 16, 4))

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

        When tensor parallelism is enabled (``world_size > 1``), every rank
        unconditionally participates in one step-level consensus vote so warm
        steps with identical cached keysets can skip per-projection TP votes.
        """
        if key is None:
            key = digest
        self._input = None
        self._key = None
        self._active_step = None
        self._active_step_world_size = 0
        if not self.max_bytes or torch.is_grad_enabled() or torch.compiler.is_compiling():
            return
        self._key = key if key is not None else tensor_digest(embedding)
        self._input = weakref.ref(embedding)
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

        world_size = get_tensor_model_parallel_world_size()
        if world_size <= 1:
            return
        step_map = self._step_entries.get(self._key)
        ready = bool(step_map)
        if ready:
            assert step_map is not None
            try:
                for (name, settings), (mod_ref, sig, _) in step_map.items():
                    mod = mod_ref()
                    cached = self._entries.get((self._key, name, settings))
                    if (
                        mod is None
                        or cached is None
                        or cached[0] != sig
                        or self._has_forward_hooks(mod)
                        or self._signature(mod) != sig
                    ):
                        ready = False
                        break
            except RuntimeError:
                ready = False
        tp_group = get_tp_group()
        rank = getattr(tp_group, "rank_in_group", None)
        if rank is None:
            from vllm.distributed import get_tensor_model_parallel_rank

            rank = get_tensor_model_parallel_rank()
        vote_values = [0] * (1 + 4 * world_size)
        if ready and step_map is not None:
            vote_values[0] = 1
            vote_values[1 + 4 * rank : 5 + 4 * rank] = self._step_keyset_words(self._key, step_map)
        reduced = tp_group.all_reduce(torch.tensor(vote_values, device=embedding.device, dtype=torch.int32)).tolist()
        ref = reduced[1:5]
        if (
            reduced[0] == world_size
            and any(ref)
            and all(reduced[1 + 4 * r : 5 + 4 * r] == ref for r in range(1, world_size))
        ):
            assert step_map is not None
            # Snapshot the agreed keyset for this step; project() pops keys as
            # they hit so repeated or unexpected keys fall back rank-consistently.
            self._active_step = dict(step_map)
            self._active_step_world_size = world_size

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
        settings = self._numerical_settings(embedding.device.type)
        key = self._key, name, settings
        from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

        world_size = get_tensor_model_parallel_world_size()
        active = self._active_step
        if world_size > 1 and active is not None and self._active_step_world_size == world_size:
            step_entry = active.pop((name, settings), None)
            if step_entry is not None:
                self.hits += 1
                return step_entry[2]
            self._active_step = None
            self._active_step_world_size = 0
        signature: tuple[Any, ...] | None
        try:
            signature = self._signature(module)
            if self._has_forward_hooks(module):
                # A linear hook may mutate weights or transform the output;
                # executing it only on misses would change its semantics.
                signature = None
        except RuntimeError:
            # Inference tensors without version counters cannot establish that
            # weights stayed unchanged. Still participate in the TP vote.
            signature = None
        cached = self._entries.get(key)
        hit = signature is not None and cached is not None and cached[0] == signature
        if world_size > 1:
            vote = torch.tensor([int(hit)], device=embedding.device, dtype=torch.int32)
            hit = int(get_tp_group().all_reduce(vote).item()) == world_size
        if hit:
            assert cached is not None
            self.hits += 1
            if signature is not None:
                self._record_step_entry(key, module, signature, cached[1])
            return cached[1]
        self.misses += 1
        value = (
            self._lookup_precomputed(name, embedding, signature) if world_size == 1 and signature is not None else None
        )
        if value is None:
            value = compute()
        self._store(key, signature, value, module=module)
        return value

    def _record_step_entry(
        self,
        key: tuple[Any, str, tuple[Any, ...]],
        module: nn.Module,
        signature: tuple[Any, ...],
        owned_value: torch.Tensor,
    ) -> None:
        step_key, name, settings = key
        step_map = self._step_entries.get(step_key)
        if step_map is None:
            if len(self._step_entries) >= 64:
                return
            step_map = {}
            self._step_entries[step_key] = step_map
        step_map[(name, settings)] = (weakref.ref(module), signature, owned_value)

    def _store(
        self,
        key: tuple[Any, str, tuple[Any, ...]],
        signature: tuple[Any, ...] | None,
        value: torch.Tensor,
        *,
        module: nn.Module | None = None,
    ) -> None:
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._bytes -= previous[2]
        step_key, name, settings = key
        step_map = self._step_entries.get(step_key)
        if step_map is not None:
            step_map.pop((name, settings), None)
            if not step_map:
                self._step_entries.pop(step_key, None)
        size = value.numel() * value.element_size()
        if signature is not None and self._bytes + size <= self.max_bytes:
            # Retain a reusable subset when a long denoising schedule exceeds
            # the budget. LRU would evict every entry before the next request
            # reaches it, producing zero hits for a repeated cyclic schedule.
            # Own the cached storage even if a provider returns workspace views.
            owned = value.detach().clone()
            self._entries[key] = (signature, owned, size)
            self._bytes += size
            if module is not None:
                self._record_step_entry(key, module, signature, owned)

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
