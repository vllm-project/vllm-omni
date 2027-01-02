# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runner-side adapters for payload metadata that affects scheduling."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from typing import Any, Protocol, cast

from vllm.logger import init_logger

from vllm_omni.core.sched.duplex_stage_work import parse_perf_chunk
from vllm_omni.data_entry_keys import OmniPayload
from vllm_omni.outputs import SchedulingMetadataUpdate

logger = init_logger(__name__)


class SchedulingMetadataAdapter(Protocol):
    """Translate runner payloads into generic scheduler-visible effects.

    Configured adapters apply to runner-owned full-payload receive. Native
    MRV2 async receive uses the built-in adapter for every streaming edge.

    Treat payload and all nested values, including tensors, as read-only.
    They may share storage with the runner's cached payload. Extraction must
    not modify them, including when it raises, so failed receives can be retried.
    """

    def extract(
        self,
        payload: OmniPayload,
        *,
        model_mode: str,
    ) -> SchedulingMetadataUpdate | None: ...


class DefaultSchedulingMetadataAdapter:
    """Adapter for the established ``meta`` and ``codes.audio`` payload schema."""

    def extract(
        self,
        payload: OmniPayload,
        *,
        model_mode: str,
    ) -> SchedulingMetadataUpdate | None:
        meta = payload.get("meta") if isinstance(payload, dict) else None
        meta = meta if isinstance(meta, dict) else {}

        resize_prompt_to = self._extract_prompt_length(payload, meta)
        prompt_token_ids = None
        if model_mode != "ar":
            prompt = meta.get("next_stage_prompt_ids")
            prompt_token_ids = (
                tuple(self._flatten(prompt)) if prompt is not None else self._extract_prompt_token_ids(payload)
            )
        duplex_perf_chunk = parse_perf_chunk(meta.get("duplex_perf_chunk"))
        chunk_step_credits = self._extract_chunk_step_credits(meta, model_mode=model_mode)
        if (
            resize_prompt_to is None
            and prompt_token_ids is None
            and duplex_perf_chunk is None
            and chunk_step_credits == 0
        ):
            return None
        return SchedulingMetadataUpdate(
            prompt_token_ids=prompt_token_ids,
            resize_prompt_to=resize_prompt_to,
            duplex_perf_chunk=duplex_perf_chunk,
            chunk_step_credits=chunk_step_credits,
        )

    @staticmethod
    def _unwrap_scalar(value: object) -> object:
        item = getattr(value, "item", None)
        if not callable(item):
            return value
        numel = getattr(value, "numel", None)
        if callable(numel):
            return item() if numel() == 1 else None
        size = getattr(value, "size", None)
        if isinstance(size, int):
            return item() if size == 1 else None
        return value

    @classmethod
    def _extract_chunk_step_credits(cls, meta: Mapping[str, object], *, model_mode: str) -> int:
        if model_mode != "ar":
            return 0
        decode_span = cls._unwrap_scalar(meta.get("decode_span"))
        if not bool(decode_span):
            return 0
        value = cls._unwrap_scalar(meta.get("committed_token_count"))
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

    @staticmethod
    def _extract_prompt_length(payload: Mapping[str, object], meta: Mapping[str, object]) -> int | None:
        value = meta.get("next_stage_prompt_len")
        if value is None and "next_stage_prompt_len" in payload:
            logger.warning_once(
                "legacy flat 'next_stage_prompt_len' key in payload; expected 'meta.next_stage_prompt_len'"
            )
            value = payload["next_stage_prompt_len"]
        return value if isinstance(value, int) and value > 0 else None

    @classmethod
    def _extract_prompt_token_ids(cls, payload: OmniPayload) -> tuple[int, ...] | None:
        codes = payload.get("codes") if isinstance(payload, dict) else None
        value = codes.get("audio") if isinstance(codes, dict) else None
        if value is None:
            return None
        # An explicit empty snapshot clears the old prompt; missing codes do not.
        return tuple(cls._flatten(value))

    @classmethod
    def _flatten(cls, value: Any) -> list[int]:
        if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "tolist"):
            value = value.detach().cpu().tolist()
        elif hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return [token_id for item in value for token_id in cls._flatten(item)]
        return [int(value)]


def resolve_scheduling_metadata_adapter(
    adapter: str | SchedulingMetadataAdapter | None,
) -> SchedulingMetadataAdapter:
    """Resolve a configured adapter without exposing payload keys to schedulers."""
    if adapter is None:
        return DefaultSchedulingMetadataAdapter()
    if isinstance(adapter, str):
        module_name, separator, attribute_name = adapter.rpartition(".")
        if not separator:
            raise ValueError("scheduling_metadata_adapter must be a fully qualified import path")
        adapter = getattr(importlib.import_module(module_name), attribute_name)
    if isinstance(adapter, type):
        adapter = adapter()
    extract = getattr(adapter, "extract", None)
    if not callable(extract):
        raise TypeError("scheduling_metadata_adapter.extract must be callable")
    try:
        inspect.signature(extract).bind(object(), model_mode="generation")
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "scheduling_metadata_adapter.extract must be callable as extract(payload, *, model_mode=...)"
        ) from exc
    return cast(SchedulingMetadataAdapter, adapter)
