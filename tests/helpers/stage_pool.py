# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Controllable submits and parallel samples shared by StagePool and orchestrator tests."""

import asyncio

from vllm.v1.engine import FinishReason

from tests.engine import test_orchestrator as turn
from vllm_omni.engine import OmniEngineCoreOutput
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

PARENT_ID = "req"
SAMPLE_IDS = ("0_req", "1_req")


class Gate:
    """Hold the next call of one client method until ``release``, then raise ``error`` or delegate."""

    def __init__(self, client, method, *, error=None):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.error = error
        self._client = client
        self._method = method
        self._inner = getattr(client, method)
        setattr(client, method, self)

    async def __call__(self, *args, **kwargs):
        setattr(self._client, self._method, self._inner)
        self.entered.set()
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return await self._inner(*args, **kwargs)


class EntryProcessor(turn.FakeOutputProcessor):
    """Fake processor that keeps the latest registered entry per request and records rollbacks."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.removed: list[str] = []
        self.committed: list[str] = []

    def add_request(self, *args, **kwargs) -> None:
        super().add_request(*args, **kwargs)
        request = kwargs["request"] if "request" in kwargs else args[0]
        self.request_states[request.request_id] = request

    def remove_request(self, request_id: str) -> None:
        self.removed.append(request_id)
        self.request_states.pop(request_id, None)

    def commit_aborted_request_state(self, request_ids, *, internal: bool) -> None:
        del internal
        for request_id in request_ids:
            self.committed.append(request_id)
            self.request_states.pop(request_id, None)


class RecordingOutputProcessor(MultimodalOutputProcessor):
    """Real multimodal processor that records every raw output it is given."""

    def __init__(self):
        super().__init__(tokenizer=None, log_stats=False)
        self.seen: list[tuple[str, list[int], FinishReason | None]] = []

    def process_outputs(self, engine_core_outputs, *args, **kwargs):
        self.seen.extend(
            (output.request_id, list(output.new_token_ids), output.finish_reason) for output in engine_core_outputs
        )
        return super().process_outputs(engine_core_outputs, *args, **kwargs)


def stale_sample(kind: str) -> OmniEngineCoreOutput:
    if kind == "error":
        return OmniEngineCoreOutput(
            request_id=SAMPLE_IDS[0],
            new_token_ids=[],
            finish_reason=FinishReason.ERROR,
            stop_reason="old sample failed",
            stage_payload=b"stale",
        )
    return OmniEngineCoreOutput(request_id=SAMPLE_IDS[0], new_token_ids=[9], stage_payload=b"stale")


def engine_request(request_id: str, n: int):
    request = turn._parallel_sample_request(n)
    request.request_id = request_id
    request.external_req_id = request_id
    request.sampling_params.detokenize = False
    return request


def sent_ids(client) -> list[str]:
    return [call[0].request_id for call in client.add_request_calls]
