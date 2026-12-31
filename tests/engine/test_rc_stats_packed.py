# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Focused regression tests for vLLM 0.36.0 engine compatibility shims.

Covers:
* ``log_stats`` -> ``collect_stats`` resolution and positional slot order,
* ``admission_stats`` updates on request removal,
* ``EngineCoreOutputs.packed_logprobs`` realignment after partitioning,
* real MsgPack roundtrip of ``OmniEngineCoreOutput.new_logprobs`` (``LogprobsLists``),
* finished-request LoRA/parent accounting.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from vllm.v1.engine import FinishReason
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.engine.output_processor import OutputProcessor as VLLMOutputProcessor
from vllm.v1.engine.output_processor import OutputProcessorOutput
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import IterationStats, LoRARequestStates, RequestStateStats
from vllm.v1.outputs import LogprobsLists, LogprobsTensors
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_engine_core_client import _resolve_collect_stats as _client_resolve
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor, OmniRequestState
from vllm_omni.outputs.output_processor import _resolve_collect_stats as _outputs_resolve
from vllm_omni.utils.vllm_compat import resolve_collect_stats

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _FakeEngineOutput:
    request_id: str
    error: object = None
    pooling_output: object = None
    finish_reason: object = None
    mm_cache_miss_hashes: tuple[str, ...] = ()
    multimodal_output: object = None
    output_type: object = None
    new_logprobs: object = None


@dataclass
class _FakeState:
    external_req_id: str = "ext"
    parent_req: object = None
    queue: object = None
    detokenizer: object = None
    streaming_input: bool = False


class _FakeAdmissionStats:
    def __init__(self) -> None:
        self.num_requests: int | None = None

    def set_num_requests(self, num_requests: int) -> None:
        self.num_requests = num_requests


def _packed(cu: list[int] | None, num_rows: int) -> LogprobsLists:
    token_ids = (np.arange(num_rows, dtype=np.int32)[:, None] * 10 + np.array([0, 1], dtype=np.int32)).reshape(
        num_rows, 2
    )
    return LogprobsLists(token_ids, -token_ids.astype(np.float32), np.arange(num_rows, dtype=np.int32), cu)


def _rows(carrier: LogprobsLists, idx: int) -> list[list[int]]:
    sliced = carrier.slice_request(idx)
    assert len(sliced.logprobs) == len(sliced.logprob_token_ids) == len(sliced.sampled_token_ranks)
    return sliced.logprob_token_ids.tolist()


@pytest.mark.parametrize("resolve", [_client_resolve, _outputs_resolve], ids=["client", "output_processor"])
def test_collect_stats_resolution_and_conflict(resolve) -> None:
    assert resolve is resolve_collect_stats
    assert resolve(True, None, owner="test", default=False) is True
    assert resolve(None, True, owner="test", default=False) is True
    assert resolve(False, False, owner="test", default=True) is False
    assert resolve(None, None, owner="test", default=True) is True
    with pytest.raises(ValueError, match="conflicting stats flags"):
        resolve(True, False, owner="test", default=False)


def test_client_init_and_output_processor_stats_contract() -> None:
    upstream = [
        name
        for name, param in inspect.signature(AsyncMPClient.__init__).parameters.items()
        if name != "self" and param.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    omni = [
        name
        for name, param in inspect.signature(StageEngineCoreClientBase.__init__).parameters.items()
        if name != "self" and param.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert upstream[:3] == ["vllm_config", "executor_class", "collect_stats"]
    assert omni == upstream
    assert MultimodalOutputProcessor(tokenizer=None, log_stats=True).collect_stats is True
    with pytest.raises(ValueError, match="conflicting stats flags"):
        MultimodalOutputProcessor(tokenizer=None, collect_stats=True, log_stats=False)


def test_state_removal_republishes_admission_count() -> None:
    admission_stats = _FakeAdmissionStats()
    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False, admission_stats=admission_stats)
    processor.request_states["r0"] = _FakeState(external_req_id="ext0")
    processor.request_states["r1"] = _FakeState(external_req_id="ext1")
    processor.remove_request("r0")
    assert admission_stats.num_requests == 1


def test_process_outputs_realigns_packed_logprobs_after_partitioning(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_process_outputs(self, engine_core_outputs, **kwargs):
        captured["outputs"] = engine_core_outputs
        captured.update(kwargs)
        return OutputProcessorOutput(request_outputs=[], reqs_to_abort=[])

    monkeypatch.setattr(VLLMOutputProcessor, "process_outputs", fake_process_outputs)

    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False)
    processor.request_states.update(
        {
            "r0": _FakeState(detokenizer=object()),
            "r1": _FakeState(detokenizer=None),
            "r2": _FakeState(detokenizer=object()),
            "r3": _FakeState(detokenizer=None),
        }
    )
    carrier = _packed([0, 1, 2, 4], 5)
    processor.process_outputs(
        [_FakeEngineOutput("r0"), _FakeEngineOutput("r1"), _FakeEngineOutput("r2"), _FakeEngineOutput("r3")],
        packed_logprobs=carrier,
    )

    outputs = captured["outputs"]
    assert isinstance(outputs, list)
    assert [eco.request_id for eco in outputs] == ["r0", "r2"]
    assert captured["first_output_idx"] == 0
    aligned = captured["packed_logprobs"]
    assert isinstance(aligned, LogprobsLists)
    assert _rows(aligned, 0) == _rows(carrier, 0)
    assert _rows(aligned, 1) == _rows(carrier, 2)


def test_repeated_request_keeps_packed_rows_across_flushes(monkeypatch) -> None:
    rows = []

    def capture(self, engine_core_outputs, *, packed_logprobs, first_output_idx, **kwargs):
        for idx, output in enumerate(engine_core_outputs, first_output_idx):
            rows.append((output.request_id, _rows(packed_logprobs, idx)))
        return OutputProcessorOutput(request_outputs=[], reqs_to_abort=[])

    monkeypatch.setattr(VLLMOutputProcessor, "process_outputs", capture)
    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False)
    processor.request_states["text"] = _FakeState(detokenizer=object())
    processor.request_states["mm"] = _FakeState(detokenizer=None)
    carrier = _packed([0, 1, 3, 4], 6)
    processor.process_outputs(
        [_FakeEngineOutput("text"), _FakeEngineOutput("mm"), _FakeEngineOutput("text")],
        packed_logprobs=carrier,
        first_output_idx=1,
    )
    assert rows == [("text", _rows(carrier, 1)), ("text", _rows(carrier, 3))]


def test_align_packed_logprobs_pads_mixed_width_legacy_rows() -> None:
    carrier = _packed([0, 1, 1], 1)
    wide = LogprobsLists(
        np.array([[100, 101, 102]], dtype=np.int32),
        np.array([[-1.0, -2.0, -3.0]], dtype=np.float32),
        np.array([0], dtype=np.int32),
        None,
    )
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(
        [_FakeEngineOutput("r0"), _FakeEngineOutput("r1", new_logprobs=wide)],
        [0, 1],
        carrier,
        0,
    )
    assert first_idx == 0
    assert aligned is not None
    assert aligned.logprob_token_ids.shape == (2, 3)
    assert aligned.logprob_token_ids[0].tolist() == [0, 1, -1]
    assert aligned.logprob_token_ids[1].tolist() == [100, 101, 102]


def test_omni_engine_core_outputs_roundtrip_through_real_msgpack() -> None:
    sampled = LogprobsLists(
        np.array([[11, 12]], dtype=np.int64),
        np.array([[-1.0, -2.0]], dtype=np.float32),
        np.array([0], dtype=np.int32),
        None,
    )
    prompt = LogprobsTensors(
        torch.tensor([[5, 6]], dtype=torch.int32),
        torch.tensor([[-0.5, -0.6]], dtype=torch.float32),
        torch.tensor([1], dtype=torch.int32),
    )
    packed = _packed([0, 1], 1)
    outputs = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id="r0",
                new_token_ids=[11],
                new_logprobs=sampled,
                new_prompt_logprobs_tensors=prompt,
            ),
            OmniEngineCoreOutput(request_id="r1", new_token_ids=[21]),
        ],
        packed_logprobs=packed,
    )

    decoded = MsgpackDecoder(OmniEngineCoreOutputs).decode(MsgpackEncoder().encode(outputs))
    first, second = decoded.outputs
    assert second.new_logprobs is None
    assert isinstance(first.new_logprobs, LogprobsLists)
    assert first.new_logprobs.logprob_token_ids.tolist() == [[11, 12]]
    assert isinstance(decoded.packed_logprobs, LogprobsLists)
    assert _rows(decoded.packed_logprobs, 0) == _rows(packed, 0)
    assert torch.equal(first.new_prompt_logprobs_tensors.logprobs, prompt.logprobs)


def test_finished_omni_request_restores_lora_and_parent_accounting(monkeypatch) -> None:
    calls: dict[str, list[tuple[object, object]]] = {"lora": [], "parent": []}
    monkeypatch.setattr(
        LoRARequestStates, "request_finished", lambda self, rid, name: calls["lora"].append((rid, name))
    )
    monkeypatch.setattr(
        ParentRequest,
        "observe_finished_request",
        staticmethod(lambda parent, stats, count: calls["parent"].append((parent, count))),
    )

    state = OmniRequestState.__new__(OmniRequestState)
    state.request_id = "int-1"
    state.external_req_id = "ext-1"
    state.parent_req = None
    state.lora_request = None
    state.lora_name = "lora-a"
    state.prompt_len = 3
    state.max_tokens_param = None
    state.num_cached_tokens = 0
    state.stats = RequestStateStats(arrival_time=0.0)
    state.stats.num_generation_tokens = 99
    state.native_text_stats = RequestStateStats(arrival_time=0.0)
    state.native_text_stats.num_generation_tokens = 5
    iteration_stats = IterationStats()

    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=True)
    processor._update_stats_from_finished(state, FinishReason.STOP, iteration_stats)

    assert calls["lora"] == [("int-1", "lora-a")]
    assert calls["parent"] == [(None, 5)]
    assert [record.request_id for record in iteration_stats.finished_requests] == ["ext-1"]


@dataclass
class _LegacyMissingBatch:
    req_ids: list[str]
    new_block_ids: list[list[int]]


@dataclass
class _StubSchedulerOutput:
    scheduled_cached_reqs: object


def test_lmcache_connector_bridges_resumed_ids_and_restores_batch(monkeypatch) -> None:
    from vllm_omni.engine.lmcache_connector import OmniLMCacheConnectorV1, _UpstreamLMCacheConnectorV1

    batch = _LegacyMissingBatch(req_ids=["r0"], new_block_ids=[[1, 2]])
    sched_out = _StubSchedulerOutput(scheduled_cached_reqs=batch)
    observed: list[tuple[frozenset[str], list[str], list[list[int]]]] = []

    def fake_ok(self, scheduler_output):
        reqs = scheduler_output.scheduled_cached_reqs
        observed.append((reqs.resumed_req_ids, reqs.req_ids, reqs.new_block_ids))
        return "meta"

    monkeypatch.setattr(_UpstreamLMCacheConnectorV1, "build_connector_meta", fake_ok)
    connector = object.__new__(OmniLMCacheConnectorV1)
    assert connector.build_connector_meta(sched_out) == "meta"  # type: ignore[arg-type]
    assert observed == [(frozenset(), ["r0"], [[1, 2]])]
    assert sched_out.scheduled_cached_reqs is batch

    def fake_boom(self, scheduler_output):
        assert scheduler_output.scheduled_cached_reqs is not batch
        raise RuntimeError("boom")

    monkeypatch.setattr(_UpstreamLMCacheConnectorV1, "build_connector_meta", fake_boom)
    with pytest.raises(RuntimeError, match="boom"):
        connector.build_connector_meta(sched_out)  # type: ignore[arg-type]
    assert sched_out.scheduled_cached_reqs is batch


def test_schedulers_call_single_arg_handle_invalid_blocks_and_verify_checksums() -> None:
    from vllm.v1.outputs import KVConnectorOutput

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
    from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler

    @dataclass
    class _FakeChecksum:
        events: list[str]

        def update_from_output(self, kv_out: KVConnectorOutput) -> None:
            self.events.append("checksum")
            kv_out.failed_recving = {"r-bad"}

    @dataclass
    class _FakeSched:
        kv_checksum: _FakeChecksum
        events: list[str]
        invalid_calls: list[set[int]]
        failed_calls: list[set[str]]

        def _handle_failed_recving(self, failed_recving: set[str]) -> set[str]:
            self.events.append("failed_recving")
            self.failed_calls.append(set(failed_recving))
            return set(failed_recving)

        def _handle_invalid_blocks(self, invalid_block_ids: set[int]) -> set[str]:
            self.events.append("invalid_blocks")
            self.invalid_calls.append(set(invalid_block_ids))
            return {"r-invalid"}

    # Verify both scheduler update_from_output methods invoke 1-arg _handle_invalid_blocks
    # and run kv_checksum.update_from_output before _handle_failed_recving.
    for cls in (OmniARScheduler, OmniGenerationScheduler):
        src = inspect.getsource(cls.update_from_output)
        assert "self._handle_invalid_blocks(kv_connector_output.invalid_block_ids)" in src
        assert "self.kv_checksum.update_from_output(kv_connector_output)" in src
        assert src.index("update_from_output(kv_connector_output)") < src.index("_handle_failed_recving")

    events: list[str] = []
    sched = _FakeSched(kv_checksum=_FakeChecksum(events), events=events, invalid_calls=[], failed_calls=[])
    kv_out = KVConnectorOutput(invalid_block_ids={7})
    sched.kv_checksum.update_from_output(kv_out)
    assert sched._handle_failed_recving(kv_out.failed_recving) == {"r-bad"}
    assert sched._handle_invalid_blocks(kv_out.invalid_block_ids) == {"r-invalid"}
    assert events == ["checksum", "failed_recving", "invalid_blocks"]
