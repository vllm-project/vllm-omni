# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The worker-side capture step: every published entry must belong to the step's batch and encode."""

from __future__ import annotations

import pytest

from vllm_omni.protocol.duplex.action_records import build_unit_payload, decode_unit_payload
from vllm_omni.worker.action_capture import ActionCaptureEncodeError, encode_action_capture_step

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _entry(session_id: str = "s1", **overrides) -> dict:
    fields = dict(
        session_id=session_id,
        stage_id=0,
        unit_index=1,
        seq=1,
        epoch=0,
        token_ids=[11],
        logprobs=[-0.25],
        action_kinds=["sampled"],
    )
    fields.update(overrides)
    return build_unit_payload(**fields)


def test_step_encodes_every_entry_and_expects_each() -> None:
    encoded, expected = encode_action_capture_step({"r0": _entry(), "r1": _entry(session_id="s2")}, ["r1", "r0"])
    assert expected == {"r0", "r1"}
    assert decode_unit_payload(encoded["r1"])["session_id"] == "s2"


def test_empty_step_encodes_nothing() -> None:
    assert encode_action_capture_step({}, ["r0"]) == ({}, set())


@pytest.mark.parametrize("key", ["r-stale", 7, None])
def test_entry_outside_the_batch_fails_the_step(key: object) -> None:
    """An entry keyed by anything but a batch request would vanish between runner and ledger."""
    with pytest.raises(ActionCaptureEncodeError, match="outside this step's batch"):
        encode_action_capture_step({"r0": _entry(), key: _entry()}, ["r0"])


def test_non_mapping_payload_fails_the_step() -> None:
    with pytest.raises(ActionCaptureEncodeError, match="must be a mapping"):
        encode_action_capture_step({"r0": "not a payload"}, ["r0"])


def test_payload_that_does_not_encode_fails_the_step() -> None:
    with pytest.raises(ValueError, match="not JSON compliant") as exc_info:
        encode_action_capture_step({"r0": _entry(logprobs=[float("nan")])}, ["r0"])
    assert not isinstance(exc_info.value, ActionCaptureEncodeError)
