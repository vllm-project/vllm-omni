# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serialize per-request duplex capture payloads onto the engine's bytes carrier."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from vllm_omni.protocol.duplex.action_records import encode_unit_payload


class ActionCaptureEncodeError(ValueError):
    """A capture entry cannot be carried: the step must fail, not report sampled-nothing."""


def encode_action_capture_step(
    entries: Mapping[str, Any], batch_req_ids: Iterable[str]
) -> tuple[dict[str, bytes], set[str]]:
    """Serialize one step's capture entries for the requests in the batch.

    Every key must be a request of this step's batch and every payload a mapping;
    the output arrays are indexed by the batch's request ids, so an entry keyed
    otherwise would vanish between the runner and the ledger and read as a step
    that sampled nothing. Returns the encoded payloads and the ids expected to
    carry one.

    Raises:
        ActionCaptureEncodeError: On a key outside the batch or a non-mapping payload.
        ValueError: On a payload that does not JSON-encode (non-finite logprobs).
    """
    batch = set(batch_req_ids)
    outside = sorted(repr(req_id) for req_id in entries if not (isinstance(req_id, str) and req_id in batch))
    if outside:
        raise ActionCaptureEncodeError(
            "duplex action capture published entries for requests outside this step's batch: " + ", ".join(outside)
        )
    encoded: dict[str, bytes] = {}
    for req_id, unit_payload in entries.items():
        if not isinstance(unit_payload, Mapping):
            raise ActionCaptureEncodeError(f"action capture payload for {req_id!r} must be a mapping")
        encoded[req_id] = encode_unit_payload(dict(unit_payload))
    return encoded, set(encoded)


__all__ = ["ActionCaptureEncodeError", "encode_action_capture_step"]
