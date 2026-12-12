# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io
import json
from typing import Any

import numpy as np
import pytest
import requests
from urllib3.response import HTTPResponse
from vllm_omni_cosmos3_client import ActionEnvironmentClient

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize(
    "fault",
    ["mismatch", "duplicate", "missing", "index", "boolean", "nan", "rows", "after_final", "two_finals", "unknown"],
)
def test_public_stream_methods_reject_invalid_protocol(monkeypatch, batch, fault):
    partial: dict[str, Any] = {"type": "partial", "action_indices": [0, 1], "actions": [[1.0] * 10, [2.0] * 10]}
    final: dict[str, Any] = {"type": "final", "action": [[1.0] * 10, [2.0] * 10]}
    events: list[dict[str, Any]] = [partial, final]
    if fault == "mismatch":
        final["action"][1] = [3.0] * 10
    elif fault == "duplicate":
        partial["action_indices"] = [0, 0]
    elif fault == "missing":
        partial["action_indices"] = [0]
        partial["actions"] = [[1.0] * 10]
    elif fault == "index":
        partial["action_indices"] = [0, 2]
    elif fault == "boolean":
        partial["action_indices"] = [False, 1]
    elif fault == "nan":
        partial["actions"][0] = [float("nan")] * 10
    elif fault == "rows":
        partial["actions"] = [[1.0] * 10]
    elif fault == "after_final":
        events.append(partial)
    elif fault == "two_finals":
        events.append(final)
    elif fault == "unknown":
        events.append({"type": "surprise"})
    if batch:
        events = [
            {"type": "partial", "items": [dict(e, sample_index=0)]}
            if e["type"] == "partial"
            else {"type": "final", "actions": [e["action"]]}
            if e["type"] == "final"
            else e
            for e in events
        ]
    response = requests.Response()
    response.status_code = 200
    response.raw = HTTPResponse(
        body=io.BytesIO(b"".join(json.dumps(e).encode() + b"\n" for e in events)), preload_content=False
    )
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    client = ActionEnvironmentClient("http://unused", "libero", "pick", 8, 5)
    client.action_chunk_size = 2
    observation = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        if batch:
            client.predict_batch_stream([[observation]], lambda items: None)
        else:
            client.predict_stream(observation, lambda indices, actions: None)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("shape", [(4, 10), (16, 1), (16, 10)])
def test_default_client_requires_full_native_chunk(monkeypatch, batch, shape):
    rows = np.zeros(shape).tolist()
    partial = {"type": "partial", "action_indices": list(range(shape[0])), "actions": rows}
    final = {"type": "final", "action": rows}
    events = [partial, final]
    if batch:
        events = [
            {"type": "partial", "items": [dict(partial, sample_index=0)]},
            {"type": "final", "actions": [rows]},
        ]
    response = requests.Response()
    response.status_code = 200
    response.raw = HTTPResponse(
        body=io.BytesIO(b"".join(json.dumps(e).encode() + b"\n" for e in events)), preload_content=False
    )
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    client = ActionEnvironmentClient("http://unused", "libero", "pick", 8, 5)
    observation = np.zeros((8, 8, 3), dtype=np.uint8)

    def receive():
        if batch:
            return client.predict_batch_stream([[observation]], lambda items: None)
        return client.predict_stream(observation, lambda indices, actions: None)

    if shape == (16, 10):
        assert receive()["actions" if batch else "action"] == ([rows] if batch else rows)
    else:
        with pytest.raises(RuntimeError):
            receive()
