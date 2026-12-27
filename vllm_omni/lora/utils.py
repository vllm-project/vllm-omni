# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_omni.lora.request import LoRARequest


def canonical_lora_path(lora_path: str) -> str:
    """One spelling per local adapter; non-local strings (e.g. HF repo ids) pass through."""
    expanded = os.path.expanduser(lora_path)
    return os.path.realpath(expanded) if os.path.exists(expanded) else lora_path


def _adapter_files(path: str) -> list[str]:
    """Adapter files, including one subdirectory level (e.g. cold/ and warm/ banks)."""
    if not os.path.isdir(path):
        return [path] if os.path.isfile(path) else []
    entries = list(os.scandir(path))
    entries += [child for entry in entries if entry.is_dir() for child in os.scandir(entry.path)]
    return sorted(entry.path for entry in entries if entry.is_file())


def stable_lora_int_id(lora_path: str) -> int:
    """Return a deterministic positive integer ID for a LoRA adapter.

    vLLM uses `lora_int_id` as the adapter's cache key. Python's built-in
    `hash()` is intentionally randomized per process (PYTHONHASHSEED), which
    makes it unsuitable for persistent IDs. This helper derives a stable
    63-bit positive integer from the adapter path: the same for every spelling
    of a local path, and new when its files are rewritten.
    """
    path = canonical_lora_path(lora_path)
    identity = [path]
    try:
        for file in _adapter_files(path):
            stat = os.stat(file)
            name = os.path.relpath(file, path)
            identity.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}")
    except OSError as e:
        raise ValueError(f"Cannot read LoRA adapter {lora_path!r}: {e}") from e
    digest = hashlib.sha256("\0".join(identity).encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], byteorder="big", signed=False) & ((1 << 63) - 1)
    return value or 1


LORA_SCALE_ROUND_DECIMALS = 4


def round_lora_scale(scale: float) -> float:
    """Canonical scale rounding for LoRA identity.

    The scheduler batch key, the KV-cache namespace, and the LoRA manager's
    adapter/composed-adapter keys must all quantize scales identically;
    otherwise two requests can be scheduled apart yet share an adapter composed
    with a different scale (or vice versa).
    """
    return round(float(scale), LORA_SCALE_ROUND_DECIMALS)


def build_lora_batch_key(
    lora_request: LoRARequest | list[LoRARequest] | None,
    lora_scale: float | list[float] | None,
) -> tuple[tuple[int, float], ...] | None:
    """Normalize per-request LoRA identity into a comparable batch key.

    Handles a single adapter or a stacked list of adapters. The result is a
    sorted tuple of ``(lora_int_id, scale)`` pairs with scales quantized by
    ``round_lora_scale``, so the same adapter combination always batches
    together regardless of list order; ``None`` (or an empty list) means no
    LoRA.
    """
    if lora_request is None:
        return None
    requests = list(lora_request) if isinstance(lora_request, (list, tuple)) else [lora_request]
    if not requests:
        return None
    if isinstance(lora_scale, (list, tuple)):
        scales = [float(scale) for scale in lora_scale]
    else:
        scales = [float(lora_scale) if lora_scale is not None else 1.0] * len(requests)
    return tuple(
        sorted(
            (int(request.lora_int_id), round_lora_scale(scales[i] if i < len(scales) else 1.0))
            for i, request in enumerate(requests)
        )
    )


def filter_active_lora_adapters(
    lora_request: LoRARequest | list[LoRARequest] | None,
    lora_scale: float | list[float],
) -> tuple[tuple[LoRARequest, float], ...]:
    """Return request-scale pairs, excluding requests whose scale is zero."""
    requests = lora_request
    if requests is None:
        return ()
    requests = requests if isinstance(requests, (list, tuple)) else [requests]
    scales = lora_scale
    scales = scales if isinstance(scales, (list, tuple)) else [scales] * len(requests)
    if len(requests) != len(scales):
        raise ValueError("LoRA request and scale counts must match")
    return tuple((request, scale) for request, scale in zip(requests, scales) if scale != 0.0)


__all__ = [
    "LORA_SCALE_ROUND_DECIMALS",
    "build_lora_batch_key",
    "canonical_lora_path",
    "filter_active_lora_adapters",
    "round_lora_scale",
    "stable_lora_int_id",
]
