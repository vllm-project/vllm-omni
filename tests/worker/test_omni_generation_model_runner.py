# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""OmniGenerationModelRunner contracts: empty-step lifecycle, output partition,
CPU-sync vs CUDA-async dispatch, and async-chunk slot recycling."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.aux_output_connector.connector import AuxRequestOutput

from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_generation_model_runner import OmniGenerationModelRunner, check_exact_input_shape

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("randomize_inputs", [False, True])
def test_profile_run_accepts_release_flag_without_running_codec(monkeypatch, randomize_inputs):
    runner = object.__new__(OmniGenerationModelRunner)
    from vllm_omni.worker.staged_writes import StagedWrites

    runner._staged_writes = StagedWrites()
    runner.model = MagicMock(side_effect=AssertionError("profiling ran codec model"))
    synchronize = MagicMock()
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)
    runner.profile_run(randomize_inputs=randomize_inputs)
    synchronize.assert_called_once_with()
    runner.model.assert_not_called()


class _FakeStagedField:
    def __init__(self, data):
        self.np = data
        self._staged = []

    def stage_write_elem(self, idx, value):
        self._staged.append((idx, value))

    def apply_write(self):
        for idx, value in self._staged:
            self.np[idx] = value
        self._staged.clear()


def _make_runner(model_output, num_reqs=1, prompt_len=10):
    runner = object.__new__(OmniGenerationModelRunner)
    runner._retains_state_across_chunks = False
    runner._remove_request = MagicMock()
    # The pin's GPUModelRunner.__init__ always builds a DraftTokensHandler and
    # its _remove_request discards through it; tests that bind the real method
    # need the attribute on this bypass-__init__ stub.
    runner.draft_tokens_handler = SimpleNamespace(discard=MagicMock())
    from vllm_omni.worker.staged_writes import StagedWrites

    runner._staged_writes = StagedWrites()
    runner.device = torch.device("cpu")
    runner.model_config = MagicMock(hf_text_config=None)
    del runner.model_config.eos_token_id
    runner.postprocess = lambda *a, **kw: None
    runner._gen_model_output = model_output
    runner._gen_input_batch = SimpleNamespace(
        num_reqs=num_reqs, req_ids=[f"req-{i}" for i in range(num_reqs)], idx_mapping_np=np.arange(num_reqs)
    )
    runner.execute_model_state = SimpleNamespace(finished_req_ids={"finished"}, ec_connector_output=None)
    runner.kv_connector = SimpleNamespace(post_forward=MagicMock(return_value=None))
    runner.check_ep_fault = False
    runner.aux_output_connector = None
    runner.req_states = MagicMock(
        prompt_len=SimpleNamespace(np=np.full(num_reqs, prompt_len, dtype=np.int32)),
        num_computed_tokens=_FakeStagedField(np.zeros(num_reqs, dtype=np.int32)),
    )
    return runner


@pytest.mark.parametrize("aux_enabled", [False, True])
def test_control_only_step_keeps_lifecycle_and_skips_input_construction(aux_enabled):
    runner = object.__new__(OmniGenerationModelRunner)
    from vllm_omni.worker.staged_writes import StagedWrites

    runner._staged_writes = StagedWrites()
    runner._prev_step_idle = False
    runner._failed_optional_model_hooks = set()
    runner.model = SimpleNamespace()
    order = []
    for name in (
        "_prepare_native_data_plane",
        "finish_requests",
        "free_states",
        "_apply_block_table_staged_writes_if_available",
    ):
        setattr(runner, name, lambda *args, name=name: order.append(name))
    for name in ("_handle_async_chunk_updates", "add_requests", "update_requests", "_sync_native_data_plane_payloads"):
        setattr(runner, name, MagicMock(side_effect=AssertionError("control step built model inputs")))
    output = object()
    runner.kv_connector = SimpleNamespace(no_forward=lambda _s: output)
    runner._merge_ec_connector_no_forward = lambda _s, value: value
    runner._attach_native_data_plane_signals = lambda value: value
    metadata = object()
    runner.aux_output_connector = SimpleNamespace(begin_step=MagicMock()) if aux_enabled else None
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=0,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        aux_output_connector_metadata=metadata,
    )
    assert runner.execute_model(scheduler_output) is output
    assert order == [
        "_prepare_native_data_plane",
        "finish_requests",
        "free_states",
        "_apply_block_table_staged_writes_if_available",
    ]
    if aux_enabled:
        assert runner.aux_output_connector is not None
        runner.aux_output_connector.begin_step.assert_called_once_with(metadata)


@pytest.mark.parametrize("slot_exists", [False, True])
def test_cached_chunk_updates_request_and_model_state_with_or_without_slot(slot_exists):
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_omni.core.sched.output import OmniCachedRequestData

    runner = object.__new__(OmniGenerationModelRunner)
    from vllm_omni.worker.staged_writes import StagedWrites

    runner._staged_writes = StagedWrites()
    runner.add_requests = MagicMock()
    runner._remove_request = MagicMock()
    runner.req_states = SimpleNamespace(
        req_id_to_index={"req": 0} if slot_exists else {},
        max_seq_len=torch.tensor([999]),
        draft_tokens=torch.ones(1, 2, dtype=torch.long),
        prompt_len=SimpleNamespace(np=[999]),
        prefill_len=SimpleNamespace(np=[999]),
        total_len=MagicMock(),
        all_token_ids=MagicMock(),
        num_computed_tokens=MagicMock(),
        num_computed_prefill_tokens=[999],
        apply_staged_writes=MagicMock(),
    )

    runner.model_state = SimpleNamespace(
        add_request=MagicMock(),
        apply_staged_writes=MagicMock(),
        remove_request=MagicMock(),
    )
    cached = OmniCachedRequestData(
        req_ids=["req"],
        new_token_ids=[[]],
        new_block_ids=[()],
        num_computed_tokens=[0],
        num_output_tokens=[0],
        prompt_token_ids={"req": [1]},
        additional_information={"req": None},
    )
    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"req": 1},
        total_num_scheduled_tokens=1,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    writes = []
    if slot_exists:
        runner.req_states.apply_staged_writes.side_effect = lambda: writes.append(("req", runner._staged_writes.depth))
        runner.model_state.apply_staged_writes.side_effect = lambda: writes.append(
            ("model", runner._staged_writes.depth)
        )
    runner._handle_async_chunk_updates(scheduler_output)
    if slot_exists:
        assert writes == [("req", 1), ("model", 1)]
        assert runner.req_states.req_id_to_index == {"req": 0}
        assert runner.req_states.max_seq_len.tolist() == [2]
        assert not runner.req_states.draft_tokens.any()
        assert runner.req_states.prompt_len.np == [1]
        assert runner.req_states.prefill_len.np == [1]
        assert runner.req_states.num_computed_prefill_tokens == [0]
        runner.req_states.total_len.stage_write_elem.assert_called_once_with(0, 1)
        runner.req_states.all_token_ids.stage_write.assert_called_once_with(0, 0, [1])
        runner.req_states.num_computed_tokens.stage_write_elem.assert_called_once_with(0, 0)
        runner._remove_request.assert_not_called()
        runner.model_state.remove_request.assert_called_once_with(0)
        runner.add_requests.assert_not_called()
        runner.model_state.add_request.assert_called_once()
        added = runner.model_state.add_request.call_args.args[1]
    else:
        runner.add_requests.assert_called_once()
        submitted = runner.add_requests.call_args.args[0]
        assert len(submitted.scheduled_new_reqs) == 1
        added = submitted.scheduled_new_reqs[0]
        runner.model_state.add_request.assert_not_called()
        runner.model_state.remove_request.assert_not_called()
        runner.req_states.apply_staged_writes.assert_not_called()
    assert (added.req_id, added.prompt_token_ids) == ("req", [1])
    assert added.prefill_token_ids == [1]
    assert added.num_computed_tokens == 0
    assert added.sampling_params is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("retained", [False, True])
def test_generation_retains_slot_until_finish(monkeypatch, device, retained):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_omni.worker import omni_generation_model_runner as module

    output = OmniOutput(text_hidden_states=torch.empty(0), multimodal_outputs={})
    runner = _make_runner(output)
    runner._retains_state_across_chunks = retained
    runner.model_config.async_chunk = True
    runner.model = SimpleNamespace(on_requests_finished=MagicMock())
    runner._reserve_native_data_plane_outputs = MagicMock()
    runner._finalize_native_data_plane_output = lambda value: value
    runner._remove_request = GPUModelRunner._remove_request.__get__(runner)
    mapping = {"req-0": 0}
    free_indices = []

    def remove_req(req_id):
        idx = mapping.pop(req_id, None)
        if idx is not None:
            free_indices.append(idx)
        return idx

    runner.req_states.req_id_to_index = mapping
    runner.req_states.remove_request = MagicMock(side_effect=remove_req)
    model_inputs = {0: [9] * 10}
    removed_inputs = []

    def remove_model(req):
        idx = req if isinstance(req, int) else mapping.get(req)
        if idx in model_inputs:
            removed_inputs.append(model_inputs.pop(idx))

    runner.model_state = SimpleNamespace(remove_request=MagicMock(side_effect=remove_model))
    runner.pooling_runner = None
    runner.pp_handler = None
    runner.encoder_cache = None
    runner.prompt_logprobs_worker = None
    runner.lora_state = SimpleNamespace(remove_request=MagicMock())
    if device == "cuda":
        runner.device = SimpleNamespace(type="cuda")
        runner.main_stream = object()
        runner.output_copy_stream = object()
        monkeypatch.setattr(module, "_contains_cuda_tensor", lambda _: True)
        monkeypatch.setattr(module, "OmniGenerationAsyncOutput", lambda **kwargs: SimpleNamespace(**kwargs))

    runner.sample_tokens()
    if not retained:
        assert mapping == {}
        assert model_inputs == {}
        assert free_indices == [0]
        runner.req_states.remove_request.assert_called_once_with("req-0")
    else:
        assert mapping == {"req-0": 0}
        assert free_indices == []
        runner.model_state.remove_request.assert_not_called()
        runner.req_states.remove_request.assert_not_called()
    # Both completion and abort arrive at the runner as finished_req_ids.
    terminal = SimpleNamespace(finished_req_ids={"req-0"}, preempted_req_ids=set())
    runner.finish_requests(terminal)
    assert mapping == {}
    assert model_inputs == {}
    assert free_indices == [0]
    assert removed_inputs == [[9] * 10]
    runner.model.on_requests_finished.assert_called_once_with({"req-0"})


@pytest.mark.parametrize("sr", [24000, torch.tensor(24000)])
def test_generation_payloads_keep_per_request_audio_and_shared_sample_rate(sr):
    waveforms = [torch.zeros(4), torch.ones(7)]
    output = OmniOutput(text_hidden_states=torch.empty(0), multimodal_outputs={"model_outputs": waveforms, "sr": sr})

    payloads = OmniGenerationModelRunner._build_pooler_output(output, num_reqs=2)

    for payload, waveform in zip(payloads, waveforms, strict=True):
        assert payload is not None
        torch.testing.assert_close(payload["model_outputs"], waveform)
        assert int(payload["sr"]) == 24000


def test_generation_from_cpu_isolates_shared_tensors_and_distinct_sample_rates():
    from vllm_omni.worker.omni_ar_model_runner import _async_copy_mm

    waveforms = [torch.full((4,), 1.0), torch.full((7,), 2.0)]
    sample_rates = [torch.tensor(16000, dtype=torch.int32), torch.tensor(24000, dtype=torch.int32)]
    shared_scale = torch.tensor([0.5, 1.5, 2.5], dtype=torch.float32)
    shared_sr = torch.tensor(24000, dtype=torch.int32)

    distinct_payloads = OmniGenerationModelRunner._build_pooler_output_from_cpu(
        {"model_outputs": waveforms, "sr": sample_rates},
        num_reqs=2,
    )
    assert len(distinct_payloads) == 2
    for payload, waveform, expected_sr in zip(distinct_payloads, waveforms, (16000, 24000), strict=True):
        assert payload is not None
        assert payload["model_outputs"] is waveform
        torch.testing.assert_close(payload["model_outputs"], waveform)
        assert int(payload["sr"]) == expected_sr

    shared_payloads = OmniGenerationModelRunner._build_pooler_output_from_cpu(
        {"model_outputs": waveforms, "sr": shared_sr, "scale": shared_scale},
        num_reqs=2,
    )
    assert len(shared_payloads) == 2
    assert shared_payloads[0] is not None and shared_payloads[1] is not None
    assert shared_payloads[0]["sr"].data_ptr() != shared_payloads[1]["sr"].data_ptr()
    assert shared_payloads[0]["scale"].data_ptr() != shared_payloads[1]["scale"].data_ptr()
    shared_payloads[0]["sr"].fill_(8000)
    shared_payloads[0]["scale"].fill_(99.0)
    assert int(shared_payloads[1]["sr"]) == 24000
    torch.testing.assert_close(shared_payloads[1]["scale"], torch.tensor([0.5, 1.5, 2.5], dtype=torch.float32))

    # Fast path: repeated references in an aligned list (as produced by Audex
    # Code2Wav and preserved by _async_copy_mm) must be isolated while distinct
    # waveforms remain zero-copy.
    raw_sr = torch.tensor(24000, dtype=torch.int32)
    copied = _async_copy_mm(
        {"model_outputs": [torch.full((4,), 1.0), torch.full((7,), 2.0)], "sr": [raw_sr, raw_sr]},
        pin_memory=False,
    )
    assert copied["sr"][0] is copied["sr"][1]
    fast_payloads = OmniGenerationModelRunner._build_pooler_output_from_cpu(copied, num_reqs=2)
    assert len(fast_payloads) == 2
    assert fast_payloads[0] is not None and fast_payloads[1] is not None
    assert fast_payloads[0]["model_outputs"] is copied["model_outputs"][0]
    assert fast_payloads[1]["model_outputs"] is copied["model_outputs"][1]
    assert fast_payloads[0]["sr"].data_ptr() != fast_payloads[1]["sr"].data_ptr()
    fast_payloads[0]["sr"].fill_(8000)
    assert int(fast_payloads[1]["sr"]) == 24000
    assert int(raw_sr) == 24000
    torch.testing.assert_close(fast_payloads[0]["model_outputs"], torch.full((4,), 1.0))
    torch.testing.assert_close(fast_payloads[1]["model_outputs"], torch.full((7,), 2.0))

    # Fallback recursive path: a non-tensor sibling disables the fast path, yet
    # top-level and nested repeated tensor lists must still be isolated while
    # distinct waveforms stay zero-copy.
    fallback_waveforms = [torch.full((4,), 3.0), torch.full((6,), 4.0)]
    fallback_sr = torch.tensor(24000, dtype=torch.int32)
    nested_sr = torch.tensor(48000, dtype=torch.int32)
    expanded_sr = torch.tensor([16000], dtype=torch.int32).expand(2)
    fallback_payloads = OmniGenerationModelRunner._build_pooler_output_from_cpu(
        {
            "model_outputs": fallback_waveforms,
            "sr": [fallback_sr, fallback_sr],
            "expanded_sr": expanded_sr,
            "meta": {"nested_sr": [nested_sr, nested_sr], "tag": "fallback"},
        },
        num_reqs=2,
    )
    assert len(fallback_payloads) == 2
    assert fallback_payloads[0] is not None and fallback_payloads[1] is not None
    assert fallback_payloads[0]["model_outputs"].data_ptr() == fallback_waveforms[0].data_ptr()
    assert fallback_payloads[1]["model_outputs"].data_ptr() == fallback_waveforms[1].data_ptr()
    assert fallback_payloads[0]["sr"].data_ptr() != fallback_payloads[1]["sr"].data_ptr()
    assert fallback_payloads[0]["expanded_sr"].data_ptr() != fallback_payloads[1]["expanded_sr"].data_ptr()
    assert fallback_payloads[0]["meta.nested_sr"].data_ptr() != fallback_payloads[1]["meta.nested_sr"].data_ptr()
    fallback_payloads[0]["sr"].fill_(8000)
    fallback_payloads[0]["expanded_sr"].fill_(11025)
    fallback_payloads[0]["meta.nested_sr"].fill_(12000)
    assert int(fallback_payloads[1]["sr"]) == 24000
    assert int(fallback_payloads[1]["expanded_sr"]) == 16000
    assert int(fallback_payloads[1]["meta.nested_sr"]) == 48000
    assert fallback_payloads[0]["meta.tag"] == "fallback"
    assert fallback_payloads[1]["meta.tag"] == "fallback"

    # Packed disjoint slices stay zero-copy; overlapping slices and repeated
    # empty tensors are isolated.
    packed = torch.arange(8, dtype=torch.float32)
    disjoint = [packed[:3], packed[3:]]
    overlap_buf = torch.arange(7, dtype=torch.float32)
    overlapping = [overlap_buf[:5], overlap_buf[2:]]
    shared_empty = torch.empty(0, dtype=torch.float32)
    view_payloads = OmniGenerationModelRunner._build_pooler_output_from_cpu(
        {"disjoint": disjoint, "overlapping": overlapping, "empty": [shared_empty, shared_empty]},
        num_reqs=2,
    )
    assert view_payloads[0] is not None and view_payloads[1] is not None
    assert view_payloads[0]["disjoint"] is disjoint[0]
    assert view_payloads[1]["disjoint"] is disjoint[1]
    assert view_payloads[0]["empty"] is not view_payloads[1]["empty"]
    view_payloads[0]["overlapping"].fill_(-1.0)
    torch.testing.assert_close(view_payloads[1]["overlapping"], torch.arange(2, 7, dtype=torch.float32))


@pytest.mark.parametrize(
    ("key", "bad_list"),
    [
        ("model_outputs", []),
        ("model_outputs", [torch.zeros(4)]),
        ("model_outputs", [torch.tensor(1.0)]),
        ("model_outputs", [torch.tensor([[1.0, 2.0], [3.0, 4.0]])]),
        ("model_outputs", [torch.zeros(4), torch.ones(4), torch.full((4,), 2.0)]),
    ],
)
@pytest.mark.parametrize("from_cpu", [False, True])
def test_generation_payloads_reject_misaligned_per_request_lists(caplog, key, bad_list, from_cpu):
    mm = {
        key: bad_list,
        "codes": {"audio": [torch.ones(3)]},
        "sr": 24000,
        "meta": {"dims": [16, 32], "empty": [], "optional_tags": [None]},
    }
    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_generation_model_runner"):
        if from_cpu:
            payloads = OmniGenerationModelRunner._build_pooler_output_from_cpu(mm, num_reqs=2)
        else:
            payloads = OmniGenerationModelRunner._build_pooler_output(
                OmniOutput(text_hidden_states=torch.empty(0), multimodal_outputs=mm),
                num_reqs=2,
            )

    assert len(payloads) == 2
    for payload in payloads:
        assert payload is not None
        assert key not in payload
        assert "codes.audio" not in payload
        assert int(payload["sr"]) == 24000
        assert payload["meta.dims"] == [16, 32]
        assert payload["meta.empty"] == []
        assert payload["meta.optional_tags"] == [None]
    assert any(key in record.getMessage() for record in caplog.records)
    assert any("codes.audio" in record.getMessage() for record in caplog.records)
    assert not any("meta.optional_tags" in record.getMessage() for record in caplog.records)


def test_sample_tokens_cpu_sync_drops_misaligned_scalar_list_instead_of_broadcasting(caplog):
    output = OmniOutput(
        text_hidden_states=torch.empty(0),
        multimodal_outputs={"model_outputs": [torch.tensor(9.0)], "sr": 24000},
    )
    runner = _make_runner(output, num_reqs=2)
    runner._reserve_native_data_plane_outputs = MagicMock()
    runner._finalize_native_data_plane_output = MagicMock(side_effect=lambda value: value)

    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_generation_model_runner"):
        result = OmniGenerationModelRunner.sample_tokens(runner)

    assert isinstance(result, OmniModelRunnerOutput)
    assert len(result.multimodal_outputs) == 2
    for row in result.multimodal_outputs:
        assert set(row) == {"sr"}
        assert int(row["sr"]) == 24000
    assert any("model_outputs" in record.getMessage() for record in caplog.records)


def test_sample_tokens_cpu_sync_owns_outputs_and_runs_connector_last():
    waveform = torch.arange(4, dtype=torch.float32)
    output = OmniOutput(text_hidden_states=torch.empty(0), multimodal_outputs={"codes": {"audio": [waveform]}})
    runner = _make_runner(output, num_reqs=1)
    runner._reserve_native_data_plane_outputs = MagicMock()
    runner._finalize_native_data_plane_output = MagicMock(side_effect=lambda value: value)

    def post_forward(_finished):
        assert runner.req_states.num_computed_tokens.np.tolist() == [10]

    runner.kv_connector.post_forward.side_effect = post_forward
    result = OmniGenerationModelRunner.sample_tokens(runner)
    assert isinstance(result, OmniModelRunnerOutput)
    # Reserve precedes finalize; connector runs after token state is applied.
    runner._reserve_native_data_plane_outputs.assert_called_once_with(result)
    runner.kv_connector.post_forward.assert_called_once_with({"finished"})
    waveform.fill_(-1)
    assert torch.equal(result.multimodal_outputs[0]["codes.audio"], torch.arange(4, dtype=torch.float32))


def test_sample_tokens_uses_async_output_for_cuda_and_snapshots_req_ids(monkeypatch):
    from vllm_omni.worker import omni_generation_model_runner as generation_runner

    output = OmniOutput(text_hidden_states=torch.zeros(1), multimodal_outputs={"model_outputs": [torch.randn(4)]})
    runner = _make_runner(output, num_reqs=1)
    runner.device = SimpleNamespace(type="cuda")
    runner.main_stream = object()
    runner.output_copy_stream = object()
    runner.model_config.async_chunk = True
    runner._release_generation_slots = MagicMock()
    runner._finalize_native_data_plane_output = MagicMock()
    monkeypatch.setattr(generation_runner, "_contains_cuda_tensor", lambda _: True)
    captured = {}

    class _FakeAsyncOutput:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(generation_runner, "OmniGenerationAsyncOutput", _FakeAsyncOutput)
    input_batch = runner._gen_input_batch
    result = generation_runner.OmniGenerationModelRunner.sample_tokens(runner)

    assert isinstance(result, _FakeAsyncOutput)
    assert captured["finalize_output"] is runner._finalize_native_data_plane_output
    assert captured["model_runner_output"].sampled_token_ids == [[]]
    runner._release_generation_slots.assert_called_once()
    output_req_ids = captured["model_runner_output"].req_ids
    input_batch.req_ids[0] = "reused"  # snapshot must insulate the published output
    assert output_req_ids == ["req-0"]


def test_generation_aux_output_copies_and_materializes_without_sampling(monkeypatch):
    from vllm_omni.worker import omni_generation_model_runner as module

    events = []

    class PendingOutput:
        def enqueue_cpu_copy(self, *, num_sampled, num_rejected):
            np.testing.assert_array_equal(num_sampled, [0])
            np.testing.assert_array_equal(num_rejected, [0])
            events.append("copy")

        def process_output(self):
            assert events == ["copy", "record", "synchronize"]
            return {"req-0": AuxRequestOutput(0, np.array([[2, 3]], dtype=np.uint8))}

    class CopyEvent:
        def record(self, stream):
            events.append("record")

        def synchronize(self):
            events.append("synchronize")

    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: CopyEvent())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(module, "_async_copy_mm", lambda *a, **kw: {})
    output = OmniModelRunnerOutput(req_ids=["req-0"], sampled_token_ids=[[]])
    result = module.OmniGenerationAsyncOutput(
        model_runner_output=output,
        multimodal_outputs={},
        num_reqs=1,
        main_stream=object(),
        copy_stream=SimpleNamespace(wait_stream=lambda stream: None),
        pending_aux_output=PendingOutput(),
    ).get_output()

    assert result.sampled_token_ids == [[]]
    np.testing.assert_array_equal(result.aux_output_connector_output["req-0"].rows, [[2, 3]])


def test_pending_aux_output_forces_async_delivery_without_cuda_payload(monkeypatch):
    from vllm_omni.worker import omni_generation_model_runner as module

    runner = _make_runner(OmniOutput(text_hidden_states=torch.empty(0), multimodal_outputs={}))
    runner.device = SimpleNamespace(type="cuda")
    runner.main_stream = object()
    runner.output_copy_stream = object()
    pending = object()
    runner.aux_output_connector = SimpleNamespace(prepare_output=MagicMock(return_value=pending))
    runner._reserve_native_data_plane_outputs = MagicMock()
    runner._release_generation_slots = MagicMock()
    runner._finalize_native_data_plane_output = MagicMock()
    captured = {}

    class AsyncOutput:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(module, "OmniGenerationAsyncOutput", AsyncOutput)
    input_batch = runner._gen_input_batch
    result = runner.sample_tokens()

    assert isinstance(result, AsyncOutput)
    runner.aux_output_connector.prepare_output.assert_called_once_with(input_batch)
    assert captured["pending_aux_output"] is pending


@pytest.mark.parametrize("exact", [True, False])
def test_exact_input_shape_models_reject_padded_batches(exact):
    # Qwen3-Omni Code2Wav splits input_ids by seq_token_counts (#6712).
    model = SimpleNamespace(requires_exact_input_shape=exact)
    check_exact_input_shape(model, torch.zeros(32, dtype=torch.long), 32)
    check_exact_input_shape(model, None, 16)
    if exact:
        with pytest.raises(RuntimeError, match="exact input shape"):
            check_exact_input_shape(model, torch.zeros(48, dtype=torch.long), 32)
    else:
        check_exact_input_shape(model, torch.zeros(48, dtype=torch.long), 32)


@pytest.mark.parametrize("retained", [False, True])
def test_pending_generation_reruns_its_unit_and_keeps_its_slot(retained):
    output = OmniOutput(
        text_hidden_states=torch.empty(0),
        multimodal_outputs={"audio": [torch.zeros(2), torch.ones(2)]},
    )
    runner = _make_runner(output, num_reqs=2)
    runner._retains_state_across_chunks = retained
    runner.model = SimpleNamespace(get_pending_generation_request_ids=lambda: {"req-1", "other"})
    runner.model_config.async_chunk = True
    runner._remove_request = MagicMock()
    runner._reserve_native_data_plane_outputs = MagicMock()
    runner._finalize_native_data_plane_output = MagicMock(side_effect=lambda value: value)

    result = OmniGenerationModelRunner.sample_tokens(runner)

    assert result.pending_generation_req_ids == {"req-1"}
    # The finished unit is marked computed; the pending one is re-run.
    assert runner.req_states.num_computed_tokens.np.tolist() == [10, 0]
    if retained:
        runner._remove_request.assert_not_called()
    else:
        runner._remove_request.assert_called_once_with("req-0")


@pytest.mark.parametrize("cached", [False, True])
def test_prewarm_runs_after_finish_and_only_on_consecutive_idle_steps(cached):
    from vllm.v1.core.sched.output import CachedRequestData

    from vllm_omni.core.sched.output import OmniRequestPrewarm, OmniSchedulerOutput

    runner = object.__new__(OmniGenerationModelRunner)
    runner.encoder_cache = None
    runner._prev_step_idle = False
    runner._failed_optional_model_hooks = set()
    events = []
    runner.model = SimpleNamespace(
        on_requests_added=lambda payload: events.append(("added", payload)),
        run_idle_prefetch=lambda: events.append(("prefetch", torch.is_inference_mode_enabled())),
    )
    runner.finish_requests = lambda s: events.append(("finished", s.finished_req_ids))
    for name in (
        "_prepare_native_data_plane",
        "free_states",
        "_handle_async_chunk_updates",
        "add_requests",
        "update_requests",
        "_sync_native_data_plane_payloads",
        "_apply_block_table_staged_writes_if_available",
    ):
        setattr(runner, name, MagicMock())
    runner.aux_output_connector = None
    output = object()
    runner.kv_connector = SimpleNamespace(no_forward=lambda s: output)
    runner._merge_ec_connector_no_forward = lambda s, value: value
    runner._attach_native_data_plane_signals = lambda value: value
    cached_reqs = CachedRequestData.make_empty()
    if cached:
        cached_reqs.req_ids = ["req"]
    prewarms = [OmniRequestPrewarm(request_id="req", payload={})]
    scheduler = OmniSchedulerOutput(
        total_num_scheduled_tokens=0,
        num_scheduled_tokens={},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_reqs,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids={"req"},
        free_encoder_mm_hashes=[],
        pending_request_prewarms=prewarms,
    )
    assert runner.execute_model(scheduler) is output
    assert events == [("finished", {"req"}), ("added", prewarms)]
    scheduler.finished_req_ids = set()
    scheduler.pending_request_prewarms = []
    assert runner.execute_model(scheduler) is output
    assert events[-2:] == [("finished", set()), ("prefetch", True)]
    # Stop immediately before input construction to exercise the busy/dummy
    # transition without allocating CUDA buffers in this CPU lifecycle test.
    scheduler.total_num_scheduled_tokens = 1
    scheduler.num_scheduled_tokens = {"req": 1}
    runner.gather_batch_req_state = MagicMock(side_effect=LookupError("before forward"))
    events.clear()
    with pytest.raises(LookupError, match="before forward"):
        runner.execute_model(scheduler, dummy_run=True)
    assert events == []
    assert not runner._prev_step_idle
    scheduler.total_num_scheduled_tokens = 0
    scheduler.num_scheduled_tokens = {}
    runner.execute_model(scheduler)
    assert events == [("finished", set())]
    runner.execute_model(scheduler)
    assert events[-2:] == [("finished", set()), ("prefetch", True)]
    scheduler.total_num_scheduled_tokens = 1
    scheduler.num_scheduled_tokens = {"req": 1}
    with pytest.raises(LookupError, match="before forward"):
        runner.execute_model(scheduler)
    assert not runner._prev_step_idle
    scheduler.total_num_scheduled_tokens = 0
    scheduler.num_scheduled_tokens = {}
    events.clear()
    runner.execute_model(scheduler)
    assert events == [("finished", set())]


def test_optional_prefetch_failure_is_logged_once_and_can_retry(monkeypatch):
    from vllm_omni.worker import omni_generation_model_runner as module

    runner = object.__new__(OmniGenerationModelRunner)
    runner._failed_optional_model_hooks = set()
    hook = MagicMock(side_effect=[RuntimeError("cold cache"), RuntimeError("cold cache"), None])
    runner.model = SimpleNamespace(run_idle_prefetch=hook)
    log = MagicMock()
    monkeypatch.setattr(module, "logger", log)
    for _ in range(3):
        runner._call_optional_model_hook("run_idle_prefetch")
    assert hook.call_count == 3
    assert log.warning.call_count == 1
    assert log.debug.call_count == 1
    runner._call_optional_model_hook("absent")


def test_flat_generation_snapshot_partitions_ragged_audio_and_scalar_columns():
    audio = [torch.empty(0), torch.arange(3, dtype=torch.float32), torch.ones(1)]
    epoch = torch.tensor([6, 2, -1], dtype=torch.int32)
    flags = torch.tensor([True, False, True])
    snapshot = {"model_outputs": audio, "meta.duplex_epoch": epoch, "meta.turn_end": flags}
    rows = OmniGenerationModelRunner._build_pooler_output_from_cpu(snapshot, 3)
    for i, row in enumerate(rows):
        assert torch.equal(row["model_outputs"], audio[i])
        assert torch.equal(row["meta.duplex_epoch"], epoch[i])
        assert torch.equal(row["meta.turn_end"], flags[i])
    rows[0]["meta.duplex_epoch"].fill_(9)
    assert rows[1]["meta.duplex_epoch"].item() == 2

    snapshot["meta"] = {"broadcast": torch.tensor(17), "turn": epoch}
    rows = OmniGenerationModelRunner._build_pooler_output_from_cpu(snapshot, 3)
    assert [row["meta.turn"].item() for row in rows] == [9, 2, -1]
    assert all(row["meta.broadcast"].item() == 17 for row in rows)


@pytest.mark.parametrize("parked", [False, True], ids=["running", "streaming-wait"])
@pytest.mark.parametrize(
    "finished_status",
    ["FINISHED_STOPPED", "FINISHED_ABORTED", "FINISHED_ERROR"],
    ids=["finish", "abort", "error"],
)
def test_terminal_requests_clear_soprano_failures(parked, finished_status):
    # Resolve these types after vllm_omni's request/status patch is imported.
    from collections import defaultdict
    from unittest.mock import Mock

    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
    from vllm.v1.request import Request, RequestStatus

    from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
    from vllm_omni.model_executor.models.soprano.soprano_decoder import SopranoDecoderForGeneration
    from vllm_omni.model_executor.models.soprano.streaming import DecoderWindow

    terminal_status = RequestStatus[finished_status]
    # Run the real scheduler finish/free path and the V2 runner's
    # finish_requests path. Only memory allocation and device work are CPU stubs.
    requests = {
        rid: Request(
            request_id=rid, prompt_token_ids=[1], sampling_params=SamplingParams(max_tokens=2), pooling_params=None
        )
        for rid in ["failed", "active"]
    }
    for request in requests.values():
        request.status = RequestStatus.WAITING_FOR_STREAMING_REQ if parked else RequestStatus.RUNNING
    # __new__ skips constructor setup. These fields mirror the state read by
    # OmniSchedulerMixin.finish_requests (queue cleanup) and vLLM Scheduler's
    # _free_request/_free_request_blocks. If those paths gain a field dependency,
    # update this CPU fixture; an AttributeError here can mean missing setup.
    scheduler = object.__new__(OmniGenerationScheduler)
    scheduler.requests = requests.copy()
    scheduler.running = [] if parked else list(requests.values())
    scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler.kv_holding_waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler.async_kv_waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler._parked_reserved_blocks = 0
    scheduler._parked_reservations = {}
    scheduler._kv_transfer_req_ids = set()
    scheduler.deferred_waiting = set(requests.values()) if parked else set()
    scheduler.num_waiting_for_streaming_input = len(requests) if parked else 0
    scheduler._outputs_awaiting_stage_payload = {}
    scheduler.input_coordinator = None
    scheduler._inflight_prefills = set()
    scheduler._kv_fetch_stages = None
    scheduler.connector = scheduler.ec_connector = scheduler.aux_output_connector = None
    scheduler.encoder_cache_manager = Mock(spec=["free"])
    scheduler._pending_encoder_input_ids = {}
    scheduler.kv_cache_manager = Mock(spec=["free"])
    scheduler.defer_block_free = False
    scheduler.finished_req_ids = set()
    scheduler.finished_req_ids_dict = defaultdict(set)

    finished = scheduler.finish_requests(requests, terminal_status)
    assert {request.request_id for request in finished} == set(requests)
    assert all(request.status == terminal_status for request in finished)
    assert scheduler.finished_req_ids == set(requests)
    assert not scheduler.requests and not scheduler.running and not scheduler.deferred_waiting
    assert scheduler.num_waiting_for_streaming_input == 0
    assert scheduler.kv_cache_manager.free.call_count == len(requests)

    model = object.__new__(SopranoDecoderForGeneration)
    torch.nn.Module.__init__(model)
    peer = DecoderWindow(4)
    model._streams = {"active": DecoderWindow(4), "peer": peer}
    model._failed_streams = {"failed"}
    runner = object.__new__(OmniGenerationModelRunner)
    runner.model = model
    runner.model_state = Mock()
    runner.req_states = Mock(req_id_to_index={"peer": 0})
    runner.pooling_runner = None
    runner.speculator = None
    runner._mm_rng_state = None
    runner._remove_request = Mock()
    scheduled = SchedulerOutput.make_empty()
    scheduled.finished_req_ids = scheduler.finished_req_ids

    runner.finish_requests(scheduled)
    assert not model._failed_streams
    assert model._streams == {"peer": peer}


def test_sample_tokens_updates_pending_generation_recv_hold():
    output = OmniOutput(text_hidden_states=torch.empty(0), multimodal_outputs={})
    runner = _make_runner(output, num_reqs=2)
    runner._retains_state_across_chunks = True
    runner._reserve_native_data_plane_outputs = MagicMock()
    runner._finalize_native_data_plane_output = lambda value: value
    runner.model = SimpleNamespace(get_pending_generation_request_ids=lambda: {"req-0"})
    plane = SimpleNamespace(update_pending_generation_recv_hold=MagicMock())
    runner._omni_data_plane = plane

    result = runner.sample_tokens()

    assert result.pending_generation_req_ids == {"req-0"}
    plane.update_pending_generation_recv_hold.assert_called_once_with(["req-0", "req-1"], {"req-0"})
