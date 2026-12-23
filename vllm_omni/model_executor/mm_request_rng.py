# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker-local random streams for request-ordered multimodal sampling."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeGuard

import numpy as np
import torch
from vllm.exceptions import VLLMValidationError

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem

MM_RNG_ITEM_KEY = "mm_rng_item"


def validate_vae_generator_seed(seed: object, model_name: str) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not -(2**63) <= seed < 2**63:
        raise VLLMValidationError(f"{model_name} vae_generator_seed must be a signed 64-bit integer")
    return int(seed)


def tag_mm_rng_item(item: "MultiModalKwargsItem", modality: str, handle: int, mm_index: int) -> "MultiModalKwargsItem":
    from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItem

    # Processor-cache items can be shared across requests. Only this call's
    # shallow copy may contain a worker-local request handle.
    tagged = MultiModalKwargsItem(item)
    field = MultiModalFieldConfig.batched(modality, keep_on_cpu=True)
    tagged[MM_RNG_ITEM_KEY] = field.build_elems(MM_RNG_ITEM_KEY, torch.tensor([[handle, mm_index]]))[0]
    return tagged


@dataclass(frozen=True)
class RandomDrawSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device

    def __post_init__(self) -> None:
        device = self.device
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.index is None:
            # Resolve aliases once so later device switches cannot change the plan.
            device = torch.device(device.type, torch.get_device_module(device).current_device())
        object.__setattr__(self, "device", device)


@dataclass
class _RequestStream:
    seed: int
    specs: dict[int, RandomDrawSpec]
    generator: torch.Generator
    checkpoints: list[torch.Tensor] = field(default_factory=list)
    positions: dict[int, int] = field(init=False)
    draws: tuple[RandomDrawSpec, ...] = field(init=False)

    def __post_init__(self) -> None:
        self.positions = {index: position for position, index in enumerate(self.specs)}
        self.draws = tuple(self.specs.values())


class RequestRNGProvider:
    """Own generators/checkpoints, delegating exact draw semantics to the model.

    Checkpoints denote *logical* image positions, not executed encoder calls.
    They survive preemption and encoder eviction, but never request completion.
    All access runs on the worker's serialized eager encoder execution path.
    Seeds and metadata are validated at admission. Plan/posterior mismatches
    below are internal invariants; they must fail rather than corrupt conditioning.
    """

    def __init__(self, advance: Callable[[torch.Generator, RandomDrawSpec], None]):
        self.advance = advance
        self.handles: dict[str, int] = {}
        self.streams: dict[int, _RequestStream] = {}
        self._next_handle = 0

    def register(self, req_id: str, seed: int, specs: dict[int, RandomDrawSpec]) -> int:
        if req_id in self.handles:
            handle = self.handles[req_id]
            stream = self.streams[handle]
            if stream.seed != seed or stream.specs != specs:
                raise ValueError("Multimodal RNG plan changed within a request")
            return handle
        if not specs or len({spec.device for spec in specs.values()}) != 1:
            raise ValueError("Multimodal RNG requires a nonempty plan on one device")
        generator = torch.Generator(device=next(iter(specs.values())).device).manual_seed(seed)
        handle = self._next_handle
        self._next_handle += 1
        self.handles[req_id] = handle
        self.streams[handle] = _RequestStream(seed, dict(sorted(specs.items())), generator, [generator.get_state()])
        return handle

    def discard(self, req_id: str) -> None:
        handle = self.handles.pop(req_id, None)
        if handle is not None:
            self.streams.pop(handle, None)

    def clear(self) -> None:
        """Release every request's RNG state without reusing old handles."""
        self.handles.clear()
        self.streams.clear()

    @contextmanager
    def sample(self, handle: int, mm_index: int, actual: RandomDrawSpec) -> Iterator[torch.Generator]:
        stream = self.streams[handle]
        if stream.specs.get(mm_index) != actual:
            raise ValueError("VAE posterior does not match the request's random draw specification")
        position = stream.positions[mm_index]
        # List indices are consecutive draw boundaries, including after failure.
        start = min(position, len(stream.checkpoints) - 1)
        stream.generator.set_state(stream.checkpoints[start])
        for i in range(start, position):
            self.advance(stream.generator, stream.draws[i])
            stream.checkpoints.append(stream.generator.get_state())
        yield stream.generator
        # An exception in sampling does not commit the failed image's state.
        state = stream.generator.get_state()
        if position + 1 == len(stream.checkpoints):
            stream.checkpoints.append(state)
        else:
            stream.checkpoints[position + 1] = state


class SupportsMMRequestRNG(Protocol):
    supports_mm_request_rng: bool
    mm_rng_seed_field: str

    def bind_mm_rng_provider(self, provider: RequestRNGProvider) -> None: ...

    def get_mm_rng_specs(self, features: list["MultiModalFeatureSpec"], seed: int) -> dict[int, RandomDrawSpec]: ...

    def advance_mm_rng(self, generator: torch.Generator, spec: RandomDrawSpec) -> None: ...


def supports_mm_request_rng(model: object) -> TypeGuard[SupportsMMRequestRNG]:
    return bool(getattr(model, "supports_mm_request_rng", False))
