# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Regression tests for the vLLM 0.36.0rc0 engine-compat shims.

Three independent compatibility surfaces are covered:

* the ``log_stats`` -> ``collect_stats`` rename, which must resolve with the
  same precedence in every Omni constructor while keeping upstream's positional
  parameter order, and
* ``EngineCoreOutputs.packed_logprobs``, a batch-level carrier indexed by each
  output's position in the batch the scheduler gathered it for, which Omni's
  output processor has to realign because it hands only part of that batch to
  upstream, and
* the wire type of ``OmniEngineCoreOutput.new_logprobs``, which decides whether
  ``MsgpackDecoder`` hands its arrays to the numpy or the torch decode path.

CPU-only: nothing here starts an engine or touches a device.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.engine import FinishReason
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.engine.output_processor import OutputProcessor as VLLMOutputProcessor
from vllm.v1.engine.output_processor import OutputProcessorOutput, RequestState
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.metrics.stats import IterationStats, LoRARequestStates, RequestStateStats
from vllm.v1.outputs import LogprobsLists, LogprobsTensors
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_engine_core_client import _resolve_collect_stats as _client_resolve
from vllm_omni.outputs.output_processor import MultimodalOutputProcessor, OmniRequestState
from vllm_omni.outputs.output_processor import _resolve_collect_stats as _outputs_resolve

# ---------------------------------------------------------------------------
# log_stats / collect_stats
# ---------------------------------------------------------------------------

_RESOLVERS = pytest.mark.parametrize(
    "resolve",
    [_client_resolve, _outputs_resolve],
    ids=["stage_engine_core_client", "output_processor"],
)


@_RESOLVERS
@pytest.mark.parametrize(
    ("collect_stats", "log_stats", "expected"),
    [
        (True, None, True),
        (False, None, False),
        (None, True, True),
        (None, False, False),
        # Agreeing spellings of one flag are accepted.
        (True, True, True),
        (False, False, False),
    ],
)
def test_resolver_truth_table_is_identical_in_both_modules(resolve, collect_stats, log_stats, expected):
    assert resolve(collect_stats, log_stats, owner="test", default=False) is expected
    # The default only applies when neither name was given.
    assert resolve(collect_stats, log_stats, owner="test", default=True) is expected


@_RESOLVERS
@pytest.mark.parametrize(("collect_stats", "log_stats"), [(True, False), (False, True)])
def test_resolver_rejects_conflicting_values(resolve, collect_stats, log_stats):
    with pytest.raises(ValueError, match="conflicting stats flags"):
        resolve(collect_stats, log_stats, owner="test", default=False)


@_RESOLVERS
def test_resolver_default_applies_only_when_neither_given(resolve):
    assert resolve(None, None, owner="test", default=False) is False
    assert resolve(None, None, owner="test", default=True) is True
    with pytest.raises(TypeError, match="requires collect_stats"):
        resolve(None, None, owner="test")


def test_client_init_mirrors_upstream_positional_order():
    """``collect_stats`` must stay in upstream's third positional slot."""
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

    params = inspect.signature(StageEngineCoreClientBase.__init__).parameters
    assert params["log_stats"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["log_stats"].default is None
    # Only the sentinel default lets the resolver tell "not given" from False.
    assert params["collect_stats"].default is None


def test_make_async_mp_client_keeps_collect_stats_third():
    params = list(inspect.signature(StageEngineCoreClientBase.make_async_mp_client).parameters.values())
    assert [p.name for p in params[:3]] == ["vllm_config", "executor_class", "collect_stats"]
    assert params[2].default is None
    by_name = {p.name: p for p in params}
    assert by_name["log_stats"].kind is inspect.Parameter.KEYWORD_ONLY


def test_make_async_mp_client_rejects_conflicting_stats_flags():
    # Resolution happens before any config access, so vllm_config is never used.
    with pytest.raises(ValueError, match="conflicting stats flags"):
        StageEngineCoreClientBase.make_async_mp_client(None, object, True, log_stats=False)


def test_make_async_mp_client_rejects_client_addresses_in_metadata_slot():
    """Omni's fourth positional is ``metadata``; upstream's is ``client_addresses``."""
    with pytest.raises(TypeError, match="client_addresses"):
        StageEngineCoreClientBase.make_async_mp_client(None, object, True, {"input_address": "ipc://x"})


def test_output_processor_accepts_either_stats_flag():
    assert MultimodalOutputProcessor(tokenizer=None, collect_stats=True).collect_stats is True
    assert MultimodalOutputProcessor(tokenizer=None, log_stats=True).collect_stats is True
    assert MultimodalOutputProcessor(tokenizer=None, collect_stats=False, log_stats=False).collect_stats is False


def test_output_processor_requires_a_stats_flag():
    with pytest.raises(TypeError, match="requires collect_stats"):
        MultimodalOutputProcessor(tokenizer=None)


def test_output_processor_rejects_conflicting_stats_flags():
    with pytest.raises(ValueError, match="conflicting stats flags"):
        MultimodalOutputProcessor(tokenizer=None, collect_stats=True, log_stats=False)


class _FakeAdmissionStats:
    """Stand-in for ``SharedAdmissionStats`` (shared memory in production)."""

    def __init__(self) -> None:
        self.num_requests: int | None = None

    def set_num_requests(self, num_requests: int) -> None:
        self.num_requests = num_requests


def test_state_removal_republishes_admission_count():
    """Omni's state overrides must keep upstream's admission counter current.

    ``admission_stats`` is only read through
    ``OutputProcessor._update_admission_stats``, which upstream calls from
    add/abort/finish; this processor overrides those, so the hook has to be
    re-applied. (``add_request`` is covered by the engine-level tests that build
    real ``EngineCoreRequest``s.)
    """
    admission_stats = _FakeAdmissionStats()
    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False, admission_stats=admission_stats)
    processor.request_states["r0"] = SimpleNamespace(external_req_id="ext0", parent_req=None)
    processor.request_states["r1"] = SimpleNamespace(external_req_id="ext1", parent_req=None)

    processor.remove_request("r0")

    assert admission_stats.num_requests == 1


def test_admission_stats_stay_optional():
    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False)
    processor.request_states["r0"] = SimpleNamespace(external_req_id="ext0", parent_req=None)
    processor.remove_request("r0")  # must not raise without admission_stats
    assert processor.admission_stats is None


# ---------------------------------------------------------------------------
# packed_logprobs alignment
# ---------------------------------------------------------------------------


def _packed(cu: list[int] | None, num_rows: int) -> LogprobsLists:
    """A carrier whose row ``i`` is identifiable by its contents: ``[i*10, i*10+1]``."""
    token_ids = (np.arange(num_rows, dtype=np.int32)[:, None] * 10 + np.array([0, 1], dtype=np.int32)).reshape(
        num_rows, 2
    )
    logprobs = -token_ids.astype(np.float32)
    ranks = np.arange(num_rows, dtype=np.int32)
    return LogprobsLists(token_ids, logprobs, ranks, cu)


def _rows(carrier: LogprobsLists, idx: int) -> list[list[int]]:
    sliced = carrier.slice_request(idx)
    assert len(sliced.logprobs) == len(sliced.logprob_token_ids) == len(sliced.sampled_token_ranks)
    return sliced.logprob_token_ids.tolist()


def _eco(request_id: str, **overrides) -> SimpleNamespace:
    fields: dict[str, object] = {
        "request_id": request_id,
        "error": None,
        "pooling_output": None,
        "finish_reason": None,
        "mm_cache_miss_hashes": (),
        "multimodal_output": None,
        "output_type": None,
        "new_logprobs": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _state(*, detokenizer: bool) -> SimpleNamespace:
    # Deliberately not an OmniRequestState: this exercises only the partitioning
    # and logprob-alignment paths, not multimodal accumulation.
    return SimpleNamespace(
        queue=None,
        detokenizer=object() if detokenizer else None,
        streaming_input=False,
        external_req_id="ext",
    )


@pytest.mark.parametrize(
    ("cu", "num_rows", "idx", "expected"),
    [
        # One row per output when the scheduler sent no cumulative table.
        (None, 3, 0, (0, 1)),
        (None, 3, 2, (2, 3)),
        (None, 3, 3, None),
        # Multi-position (speculative decoding) batches.
        ([0, 1, 2, 4], 5, 0, (0, 1)),
        ([0, 1, 2, 4], 5, 2, (2, 4)),
        ([0, 1, 2, 4], 5, 3, (4, 5)),
        ([0, 1, 2, 4], 5, 4, None),
        # Outputs the scheduler gathered no logprobs for get an empty span.
        ([0, 0, 2], 3, 0, (0, 0)),
        ([2, 2, 2], 3, 1, (2, 2)),
    ],
)
def test_packed_row_span_matches_slice_request(cu, num_rows, idx, expected):
    carrier = _packed(cu, num_rows)
    span = MultimodalOutputProcessor._packed_row_span(carrier, idx)
    assert span == expected
    if span is not None and cu is not None:
        # The span is the same range upstream's own slicing would take.
        assert carrier.logprob_token_ids[span[0] : span[1]].tolist() == _rows(carrier, idx)


def test_unpartitioned_batch_forwards_upstream_carrier_untouched():
    carrier = _packed([0, 1, 2, 4], 5)
    outputs = [_eco(f"r{i}") for i in range(4)]
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1, 2, 3], carrier, 0)
    assert aligned is carrier
    assert first_idx == 0


def test_unpartitioned_batch_preserves_nonzero_offset():
    """A caller may hand over a later chunk of the batch the carrier covers."""
    carrier = _packed([0, 1, 2, 4], 5)
    outputs = [_eco("r2"), _eco("r3")]
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(outputs, [2, 3], carrier, 2)
    assert aligned is carrier
    assert first_idx == 2
    # Output "r2" still reads rows 2-3 through its original index.
    assert _rows(aligned, first_idx) == [[20, 21], [30, 31]]


def test_filtered_batch_regathers_rows_by_original_index():
    carrier = _packed([0, 1, 2, 4], 5)
    # Outputs 1 and 3 were peeled off (multimodal-only); 0 and 2 are delegated.
    outputs = [_eco("r0"), _eco("r2")]
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 2], carrier, 0)
    assert first_idx == 0
    assert aligned is not None
    assert _rows(aligned, 0) == _rows(carrier, 0)
    assert _rows(aligned, 1) == _rows(carrier, 2)
    assert len(aligned.logprobs) == 3  # one row for output 0, two for output 2


def test_filtered_batch_with_nonzero_offset_regathers_rows():
    carrier = _packed([0, 1, 2, 4], 5)
    outputs = [_eco("r3")]
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(outputs, [3], carrier, 2)
    assert first_idx == 0
    assert _rows(aligned, 0) == _rows(carrier, 3)


def test_filtered_batch_without_cumulative_table():
    carrier = _packed(None, 4)
    outputs = [_eco("r1"), _eco("r3")]
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(outputs, [1, 3], carrier, 0)
    assert first_idx == 0
    assert _rows(aligned, 0) == [[10, 11]]
    assert _rows(aligned, 1) == [[30, 31]]


def test_outputs_without_rows_keep_an_empty_slice():
    # Only output 1 of three has gathered rows.
    carrier = _packed([0, 0, 1], 1)
    outputs = [_eco("r0"), _eco("r1"), _eco("r2")]
    aligned, _ = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1, 2], carrier, 0)
    assert aligned is carrier


def test_absent_packed_input_stays_absent():
    outputs = [_eco("r0"), _eco("r1")]
    assert MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1], None, 0) == (None, 0)


def test_partitioned_batch_with_no_rows_at_all_yields_no_carrier():
    empty = _packed([0, 0], 0)
    outputs = [_eco("r0"), _eco("r2")]
    assert MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 2], empty, 0) == (None, 0)


def test_legacy_per_output_carrier_is_used_when_nothing_is_packed():
    """Omni schedulers attach ``new_logprobs``; upstream no longer reads it."""
    legacy = LogprobsTensors(
        torch.tensor([[7, 8]], dtype=torch.int32),
        torch.tensor([[-7.0, -8.0]]),
        torch.tensor([0], dtype=torch.int32),
    )
    outputs = [_eco("r0"), _eco("r1", new_logprobs=legacy)]
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1], None, 0)
    assert first_idx == 0
    assert _rows(aligned, 0) == []
    assert _rows(aligned, 1) == [[7, 8]]


def test_legacy_rows_fill_only_the_outputs_the_carrier_skipped():
    carrier = _packed([0, 1, 1], 1)  # only output 0 has packed rows
    legacy = LogprobsTensors(
        torch.tensor([[7, 8]], dtype=torch.int32),
        torch.tensor([[-7.0, -8.0]]),
        torch.tensor([0], dtype=torch.int32),
    )
    outputs = [_eco("r0"), _eco("r1", new_logprobs=legacy), _eco("r2")]
    aligned, first_idx = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1, 2], carrier, 0)
    assert first_idx == 0
    assert _rows(aligned, 0) == _rows(carrier, 0)
    assert _rows(aligned, 1) == [[7, 8]]
    assert _rows(aligned, 2) == []


def test_narrow_rows_are_padded_not_dropped():
    """A row sampled with fewer logprobs keeps its data, padded out to the batch."""
    carrier = _packed([0, 1, 1], 1)  # width 2; only output 0 has packed rows
    narrow = LogprobsTensors(
        torch.tensor([[7]], dtype=torch.int32),
        torch.tensor([[-7.0]]),
        torch.tensor([3], dtype=torch.int32),
    )
    outputs = [_eco("r0"), _eco("r1", new_logprobs=narrow)]
    aligned, _ = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1], carrier, 0)

    # The already-wide output keeps its columns byte for byte.
    assert _rows(aligned, 0) == _rows(carrier, 0)
    assert aligned.slice_request(0).logprobs.tolist() == carrier.slice_request(0).logprobs.tolist()

    # The narrow output keeps its one real column; the rest is placeholders.
    sliced = aligned.slice_request(1)
    assert sliced.logprob_token_ids.tolist() == [[7, -1]]
    assert sliced.logprobs.tolist() == [[-7.0, float("-inf")]]
    assert sliced.sampled_token_ranks.tolist() == [3]


def test_wider_rows_widen_the_batch_without_shifting_columns():
    carrier = _packed([0, 1, 1], 1)  # width 2
    wide = LogprobsTensors(
        torch.tensor([[1, 2, 3]], dtype=torch.int32),
        torch.tensor([[-1.0, -2.0, -3.0]]),
        torch.tensor([0], dtype=torch.int32),
    )
    outputs = [_eco("r0"), _eco("r1", new_logprobs=wide)]
    aligned, _ = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1], carrier, 0)

    assert aligned.logprob_token_ids.shape[1] == 3
    packed_row = carrier.slice_request(0)
    first = aligned.slice_request(0)
    # Padding only appends: the packed columns stay at their own indices, so a
    # request reading its leading num_logprobs + 1 columns is unaffected.
    assert first.logprob_token_ids.tolist() == [packed_row.logprob_token_ids[0].tolist() + [-1]]
    assert first.logprobs.tolist() == [packed_row.logprobs[0].tolist() + [float("-inf")]]

    second = aligned.slice_request(1)
    assert second.logprob_token_ids.tolist() == [[1, 2, 3]]
    assert second.logprobs.tolist() == [[-1.0, -2.0, -3.0]]


def test_malformed_rows_are_still_dropped():
    """Rows with no column axis cannot be padded coherently."""
    carrier = _packed([0, 1, 1], 1)
    malformed = LogprobsTensors(
        torch.tensor([7, 8], dtype=torch.int32),
        torch.tensor([-7.0, -8.0]),
        torch.tensor([0], dtype=torch.int32),
    )
    outputs = [_eco("r0"), _eco("r1", new_logprobs=malformed)]
    aligned, _ = MultimodalOutputProcessor._align_packed_logprobs(outputs, [0, 1], carrier, 0)
    assert _rows(aligned, 0) == _rows(carrier, 0)
    assert _rows(aligned, 1) == []


def test_process_outputs_realigns_packed_logprobs_after_partitioning(monkeypatch):
    """End-to-end: the delegated subset gets its own rows, not its neighbour's."""
    captured: dict[str, object] = {}

    def fake_process_outputs(self, engine_core_outputs, **kwargs):
        captured["outputs"] = engine_core_outputs
        captured.update(kwargs)
        return OutputProcessorOutput(request_outputs=[], reqs_to_abort=[])

    monkeypatch.setattr(VLLMOutputProcessor, "process_outputs", fake_process_outputs)

    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False)
    # r1 and r3 are generation-stage outputs (no detokenizer, no pooling): they
    # are handled locally, so the delegated batch is [r0, r2].
    processor.request_states.update(
        {
            "r0": _state(detokenizer=True),
            "r1": _state(detokenizer=False),
            "r2": _state(detokenizer=True),
            "r3": _state(detokenizer=False),
        }
    )
    carrier = _packed([0, 1, 2, 4], 5)
    processor.process_outputs(
        [_eco("r0"), _eco("r1"), _eco("r2"), _eco("r3")],
        packed_logprobs=carrier,
    )

    assert [eco.request_id for eco in captured["outputs"]] == ["r0", "r2"]
    assert captured["first_output_idx"] == 0
    aligned = captured["packed_logprobs"]
    assert _rows(aligned, 0) == _rows(carrier, 0)
    assert _rows(aligned, 1) == _rows(carrier, 2)


def test_process_outputs_skips_states_dropped_before_delegation(monkeypatch):
    """An output for an already-aborted request must not shift the rest."""
    captured: dict[str, object] = {}

    def fake_process_outputs(self, engine_core_outputs, **kwargs):
        captured["outputs"] = engine_core_outputs
        captured.update(kwargs)
        return OutputProcessorOutput(request_outputs=[], reqs_to_abort=[])

    monkeypatch.setattr(VLLMOutputProcessor, "process_outputs", fake_process_outputs)

    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False)
    processor.request_states.update({"r0": _state(detokenizer=True), "r2": _state(detokenizer=True)})
    carrier = _packed(None, 3)
    processor.process_outputs(
        [_eco("r0"), _eco("gone"), _eco("r2")],
        packed_logprobs=carrier,
    )

    assert [eco.request_id for eco in captured["outputs"]] == ["r0", "r2"]
    aligned = captured["packed_logprobs"]
    assert _rows(aligned, 0) == [[0, 1]]
    assert _rows(aligned, 1) == [[20, 21]]


def test_process_outputs_without_logprobs_forwards_none(monkeypatch):
    captured: dict[str, object] = {}

    def fake_process_outputs(self, engine_core_outputs, **kwargs):
        captured.update(kwargs)
        return OutputProcessorOutput(request_outputs=[], reqs_to_abort=[])

    monkeypatch.setattr(VLLMOutputProcessor, "process_outputs", fake_process_outputs)

    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=False)
    processor.request_states["r0"] = _state(detokenizer=True)
    processor.process_outputs([_eco("r0")])

    assert captured["packed_logprobs"] is None
    assert captured["first_output_idx"] == 0


# ---------------------------------------------------------------------------
# msgspec roundtrip of the per-output logprobs carrier
# ---------------------------------------------------------------------------


def test_omni_engine_core_outputs_roundtrip_through_real_msgpack():
    """``new_logprobs`` carries numpy ``LogprobsLists``, so it must decode as one.

    Both omni schedulers fill the field from
    ``ModelRunnerOutput.logprobs.slice_request``. While it was annotated
    ``LogprobsTensors``, ``MsgpackDecoder`` routed those arrays into
    ``_decode_tensor``, where ``getattr(torch, "<i8")`` raised and killed the
    client. Encoder and decoder here are the real upstream ones.
    """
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

    assert [eco.request_id for eco in decoded.outputs] == ["r0", "r1"]
    first, second = decoded.outputs
    assert second.new_logprobs is None

    # Per-output sampled logprobs: numpy, with dtypes preserved.
    got = first.new_logprobs
    assert isinstance(got, LogprobsLists)
    assert (got.logprob_token_ids.dtype, got.logprob_token_ids.tolist()) == (np.int64, [[11, 12]])
    assert (got.logprobs.dtype, got.logprobs.tolist()) == (np.float32, [[-1.0, -2.0]])
    assert (got.sampled_token_ranks.dtype, got.sampled_token_ranks.tolist()) == (np.int32, [0])
    assert got.cu_num_generated_tokens is None
    # A sampled carrier has no cumulative table, so a slice must name its length.
    assert got.slice_request(0, 1).logprob_token_ids.tolist() == [[11, 12]]

    # Batch-level packed logprobs survive alongside it.
    assert isinstance(decoded.packed_logprobs, LogprobsLists)
    assert decoded.packed_logprobs.cu_num_generated_tokens == [0, 1]
    assert _rows(decoded.packed_logprobs, 0) == _rows(packed, 0)

    # Prompt logprobs stay on the torch path.
    got_prompt = first.new_prompt_logprobs_tensors
    assert isinstance(got_prompt.logprob_token_ids, torch.Tensor)
    assert got_prompt.logprob_token_ids.dtype is torch.int32
    assert got_prompt.logprob_token_ids.tolist() == [[5, 6]]
    assert got_prompt.logprobs.dtype is torch.float32
    assert torch.equal(got_prompt.logprobs, prompt.logprobs)
    assert got_prompt.selected_token_ranks.tolist() == [1]


# ---------------------------------------------------------------------------
# per-request accounting on finish
# ---------------------------------------------------------------------------


def _stats(num_generation_tokens: int) -> RequestStateStats:
    stats = RequestStateStats(arrival_time=0.0)
    stats.num_generation_tokens = num_generation_tokens
    return stats


def _finished_state(cls, *, native_tokens: int | None, request_tokens: int):
    """A minimal finished request state of ``cls``.

    Built with ``__new__`` so the test does not track upstream's
    ``RequestState.__init__`` signature; only the fields the finish-time
    accounting reads are set.
    """
    state = cls.__new__(cls)
    state.request_id = "int-1"
    state.external_req_id = "ext-1"
    state.parent_req = None
    state.lora_request = None
    state.lora_name = "lora-a"
    state.prompt_len = 3
    state.max_tokens_param = None
    state.num_cached_tokens = 0
    state.stats = _stats(request_tokens)
    if native_tokens is not None:
        state.native_text_stats = _stats(native_tokens)
    return state


@pytest.fixture
def finish_spies(monkeypatch):
    """Record the two calls upstream makes alongside the finished-request record."""
    calls: dict[str, list] = {"lora": [], "parent": []}

    def fake_request_finished(self, request_id, lora_name):
        calls["lora"].append((request_id, lora_name))

    def fake_observe(parent_req, iteration_stats, num_generation_tokens):
        calls["parent"].append((parent_req, num_generation_tokens))

    monkeypatch.setattr(LoRARequestStates, "request_finished", fake_request_finished)
    monkeypatch.setattr(ParentRequest, "observe_finished_request", staticmethod(fake_observe))
    return calls


def test_finished_omni_request_restores_lora_and_parent_accounting(finish_spies):
    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=True)
    state = _finished_state(OmniRequestState, native_tokens=5, request_tokens=99)
    iteration_stats = IterationStats()

    processor._update_stats_from_finished(state, FinishReason.STOP, iteration_stats)

    assert finish_spies["lora"] == [("int-1", "lora-a")]
    # The parent aggregate gets the natively tracked count: omni feeds
    # native_text_stats, not req_state.stats.
    assert finish_spies["parent"] == [(None, 5)]
    # Exactly one finished-request record, omni's own.
    assert [record.request_id for record in iteration_stats.finished_requests] == ["ext-1"]


def test_finished_omni_request_does_not_hand_its_record_to_upstream(monkeypatch, finish_spies):
    """Upstream would append a second record, built from req_state.stats."""
    seen: list = []

    def fake_super(self, req_state, finish_reason, iteration_stats):
        seen.append(iteration_stats)

    monkeypatch.setattr(VLLMOutputProcessor, "_update_stats_from_finished", fake_super)

    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=True)
    state = _finished_state(OmniRequestState, native_tokens=5, request_tokens=99)
    processor._update_stats_from_finished(state, FinishReason.STOP, IterationStats())

    assert seen == []


def test_finished_non_omni_request_follows_upstream(finish_spies):
    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=True)
    state = _finished_state(RequestState, native_tokens=None, request_tokens=7)
    iteration_stats = IterationStats()

    processor._update_stats_from_finished(state, FinishReason.STOP, iteration_stats)

    assert [record.request_id for record in iteration_stats.finished_requests] == ["ext-1"]
    assert finish_spies["lora"] == [("int-1", "lora-a")]
    # Upstream feeds its own req_state.stats.
    assert finish_spies["parent"] == [(None, 7)]


@pytest.mark.parametrize(
    ("state_cls", "native_tokens"),
    [(OmniRequestState, 5), (RequestState, None)],
    ids=["omni", "upstream"],
)
def test_finish_accounting_is_skipped_without_iteration_stats(finish_spies, state_cls, native_tokens):
    processor = MultimodalOutputProcessor(tokenizer=None, collect_stats=True)
    state = _finished_state(state_cls, native_tokens=native_tokens, request_tokens=7)

    processor._update_stats_from_finished(state, FinishReason.STOP, None)

    assert finish_spies == {"lora": [], "parent": []}
