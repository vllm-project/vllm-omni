# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for OmniARModelRunner v2: async output staging, snapshot ownership, payload slicing."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.aux_output_connector.connector import AuxRequestOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

import vllm_omni.worker.omni_ar_model_runner as omni_ar_model_runner
from vllm_omni.core.sched.omni_scheduling_coordinator import uses_native_resumable_speech
from vllm_omni.model_executor.output_snapshot import PackedOutputSnapshot
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, OmniAsyncOutput
from vllm_omni.worker.output_snapshot import pack_output_snapshot

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
@pytest.mark.parametrize("decoded", [0, 4])
def test_bagel_img2img_kv_transfer_preserves_compressed_rope(monkeypatch, decoded):
    from vllm_omni.diffusion.models.bagel.bagel_transformer import Bagel, get_flattened_position_ids_extrapolate
    from vllm_omni.diffusion.models.bagel.pipeline_bagel import BagelPipeline
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVCacheTransferData, OmniKVTransferManager
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.bagel.bagel import OmniBagelForConditionalGeneration
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    model = object.__new__(OmniBagelForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model._ropes_pending, model._ropes_metadata = [], {}
    model._img2img_token_id = 99
    # Substitute only the attention kernels; keep Bagel's real position rewrite.
    model._mot_forward = lambda *args, **kwargs: torch.zeros(29, 2)
    req_ids = ["cfg_text", "cfg_img", "gen"]
    lengths = [12, 3, 14]
    positions = torch.cat([torch.arange(n) for n in lengths])
    input_ids = torch.tensor([99] * 11 + [1] + [2] * 3 + [99] * 11 + [3] * 3)
    runner = object.__new__(OmniARModelRunner)
    runner.model, runner.execute_model_state = model, None
    runner.kv_caches = [(torch.zeros(1, 32, 1, 2), torch.ones(1, 32, 1, 2))]
    runner.cache_config = SimpleNamespace(block_size=32, cache_dtype="auto")
    runner.req_states = SimpleNamespace(req_id_to_index={})
    manager = object.__new__(OmniKVTransferManager)
    received = {}

    def transfer(*, finished_reqs, kv_caches, block_size, cache_dtype, request_id_resolver):
        for req_id, data in finished_reqs.items():
            payload = manager._extract_kv_cache(
                req_id,
                data["block_ids"],
                data["seq_len"],
                kv_caches,
                block_size,
                cache_dtype,
                data.get("custom_metadata"),
            )
            received[req_id] = KVCacheTransferData.from_bytes(bytearray(payload.to_bytes()))
        return list(finished_reqs)

    monkeypatch.setattr(
        runner, "_ensure_kv_transfer_manager", lambda: SimpleNamespace(handle_finished_requests_kv_transfer=transfer)
    )

    def forward(_runner, *_args, **_kwargs):
        model(
            input_ids,
            positions,
            inputs_embeds=torch.zeros(29, 2),
            seq_token_counts=lengths,
            img2img_layouts=[(6, 4, 32, 32), None, (6, 4, 32, 32)],
        )
        runner.execute_model_state = SimpleNamespace(input_batch=SimpleNamespace(req_ids=req_ids))
        return None

    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", forward)
    runner.execute_model(SimpleNamespace(finished_requests_needing_kv_transfer={}))
    # Transfer order differs from the forward order. Metadata must remain request-local.
    finished = {rid: {"seq_len": n, "block_ids": [0]} for rid, n in zip(req_ids, lengths)}
    finished["gen"]["seq_len"] += decoded
    runner._handle_kv_transfer_pre(
        SimpleNamespace(finished_requests_needing_kv_transfer={rid: finished[rid] for rid in reversed(req_ids)})
    )
    assert model._ropes_pending == []

    bagel = object.__new__(Bagel)
    torch.nn.Module.__init__(bagel)
    bagel.max_latent_size, bagel.latent_downsample = 64, 16
    bagel.latent_channel, bagel.latent_patch_size = 16, 2
    bagel.get_flattened_position_ids = get_flattened_position_ids_extrapolate
    bagel.config = SimpleNamespace(llm_config=SimpleNamespace(num_hidden_layers=1))
    pipeline = object.__new__(BagelPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.bagel, pipeline.device = bagel, torch.device("cpu")
    pipeline.language_model = SimpleNamespace(vocab_size=100)
    pipeline.new_token_ids = {"start_of_image": 1, "end_of_image": 2}
    sampling = OmniDiffusionSamplingParams(height=32, width=32, seed=52, num_inference_steps=15)
    sampling.past_key_values = SimpleNamespace(**received["gen"]["layer_blocks"])
    sampling.kv_metadata = received["gen"]["metadata"]
    for role in ("cfg_text", "cfg_img"):
        setattr(sampling, role + "_past_key_values", SimpleNamespace(**received[role]["layer_blocks"]))
        setattr(sampling, role + "_kv_metadata", received[role]["metadata"])
    prepared = pipeline._forward_single({"prompt": "edit", "modalities": ["img2img"]}, sampling, prepare_only=True)
    assert prepared["gen_context"]["ropes"] == [5 + decoded]
    assert prepared["cfg_text_context"]["ropes"] == [3]
    assert prepared["cfg_img_context"]["ropes"] == [3]
    assert prepared["generation_input"]["packed_position_ids"].tolist() == [5 + decoded] * 6
    assert prepared["cfg_text_packed_position_ids"].tolist() == [3] * 6
    assert sampling.kv_metadata["image_shape"] == [32, 32]


@pytest.mark.parametrize("step", ["dummy", "empty", "failed", "no_hook"])
@pytest.mark.cpu
def test_pending_metadata_only_flushes_after_a_real_successful_forward(monkeypatch, step):
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    runner = object.__new__(OmniARModelRunner)
    flush = MagicMock()
    runner.model = SimpleNamespace(**({} if step == "no_hook" else {"flush_pending_metadata": flush}))
    runner.execute_model_state = SimpleNamespace(input_batch=SimpleNamespace(req_ids=["previous"]))
    monkeypatch.setattr(runner, "_handle_kv_transfer_pre", lambda _: None)
    output = object()

    def forward(_runner, *_args, **_kwargs):
        if step == "failed":
            raise RuntimeError("forward failed")
        if step != "empty":
            runner.execute_model_state = SimpleNamespace(input_batch=SimpleNamespace(req_ids=["current"]))
        return output

    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", forward)
    runner._pending_duplex_draft = (object(),) * 5
    if step == "failed":
        with pytest.raises(RuntimeError, match="forward failed"):
            runner.execute_model(SimpleNamespace())
    else:
        assert runner.execute_model(SimpleNamespace(), dummy_run=step == "dummy") is output
    assert runner._pending_duplex_draft is None
    if step == "no_hook":
        flush.assert_not_called()
    else:
        flush.assert_called_once_with(())


@pytest.mark.parametrize("step", ["dummy", "failed", "capture"])
@pytest.mark.cpu
def test_bagel_unassigned_metadata_does_not_leak_into_next_forward(monkeypatch, step):
    from vllm_omni.model_executor.models.bagel.bagel import OmniBagelForConditionalGeneration
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    model = object.__new__(OmniBagelForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model._ropes_pending = []
    live_metadata = {"ropes": [7], "image_shape": [32, 32]}
    model._ropes_metadata = {"live": live_metadata}
    model._img2img_token_id = 99
    runner = object.__new__(OmniARModelRunner)
    runner.model, runner.execute_model_state = model, None
    monkeypatch.setattr(runner, "_handle_kv_transfer_pre", lambda _: None)
    fail = step == "failed"

    def attention(_input_ids, positions, *_args, **_kwargs):
        if fail:
            raise RuntimeError("attention failed after position metadata")
        return torch.zeros(len(positions), 2)

    model._mot_forward = attention

    def parent_forward(_runner, scheduler_output, *_args, **_kwargs):
        n = scheduler_output.tokens
        # Keep the real Bagel forward, position rewrite and pending producer.
        model(
            torch.full((n,), 99),
            torch.arange(n),
            inputs_embeds=torch.zeros(n, 2),
            seq_token_counts=[n],
            img2img_layouts=[(6, 4, 32, 32)],
        )
        runner.execute_model_state = SimpleNamespace(input_batch=SimpleNamespace(req_ids=scheduler_output.req_ids))
        return None

    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", parent_forward)
    excluded = SimpleNamespace(tokens=12, req_ids=["excluded"])
    if step == "capture":
        # Native graph capture invokes the model directly, bypassing the runner.
        model(
            torch.full((12,), 99),
            torch.arange(12),
            inputs_embeds=torch.zeros(12, 2),
            seq_token_counts=[12],
            img2img_layouts=[(6, 4, 32, 32)],
        )
    elif step == "failed":
        with pytest.raises(RuntimeError, match="attention failed after position metadata"):
            runner.execute_model(excluded)
    else:
        runner.execute_model(excluded, dummy_run=True)
    assert model._ropes_pending[0]["ropes"] == [3]
    assert "excluded" not in model._ropes_metadata

    fail = False
    runner.execute_model(SimpleNamespace(tokens=14, req_ids=["real"]))
    assert model.get_kv_transfer_metadata("real") == {
        "ropes": [5],
        "image_shape": [32, 32],
        "prefill_position_count": 14,
    }
    assert model._ropes_pending == []
    assert model._ropes_metadata["live"] is live_metadata


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("num_tokens", "max_num_reqs", "max_model_len", "expected_tokens"),
    [
        (32768, 1, 22800, 22800),
        (32768, 2, 22800, 32768),
        (32768, 2, 8192, 16384),
        (16384, 2, 8192, 16384),
        (1, 1, 22800, 1),
    ],
)
def test_dummy_run_respects_context_capacity(mocker, num_tokens, max_num_reqs, max_model_len, expected_tokens):
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.max_num_reqs = max_num_reqs
    runner.max_model_len = max_model_len
    parent_run = mocker.patch.object(
        omni_ar_model_runner.OmniGPUModelRunner, "_dummy_run", return_value=mocker.sentinel.outputs
    )
    assert runner._dummy_run(num_tokens, skip_attn=False, context_len=0) is mocker.sentinel.outputs
    parent_run.assert_called_once_with(expected_tokens, skip_attn=False, context_len=0)


class _FakeStream:
    def wait_stream(self, _stream) -> None:
        pass

    def wait_event(self, _event) -> None:
        pass


class _FakeEvent:
    def record(self, _stream) -> None:
        pass

    def synchronize(self) -> None:
        pass


def _async_output(req_ids=("req-0",), **overrides) -> OmniAsyncOutput:
    rid2idx = {rid: i for i, rid in enumerate(req_ids)}
    mro = omni_ar_model_runner.OmniModelRunnerOutput(list(req_ids), rid2idx, None, prompt_logprobs_dict={})
    sampler_output = SamplerOutput(torch.tensor([[123]]), None, None, torch.tensor([1]), torch.tensor([0]))
    kwargs = dict(model_runner_output=mro, sampler_output=sampler_output)
    kwargs.update(num_sampled_tokens=torch.tensor([1] * len(req_ids)), copy_event=_FakeEvent())
    kwargs.update(main_stream=_FakeStream(), copy_stream=_FakeStream())
    return OmniAsyncOutput(**(kwargs | overrides))


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("stage failure", {"bad-a": "stage failure", "bad-b": "stage failure"}),
        ({"bad-a": "missing audio", "bad-b": "empty decode"}, {"bad-a": "missing audio", "bad-b": "empty decode"}),
        ({"bad-a": "missing audio"}, {"bad-a": "missing audio", "bad-b": "Model preprocess failed for this request"}),
    ],
)
@pytest.mark.cpu
def test_async_output_applies_per_request_failure_reasons(monkeypatch, reason, expected) -> None:
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    flags = torch.tensor([True, True, False])
    sampler_output = SamplerOutput(
        torch.tensor([[123], [124], [125]]), None, None, torch.tensor([1, 1, 1]), torch.tensor([0, 0, 0])
    )
    pending = _async_output(
        req_ids=("bad-a", "bad-b", "good"), sampler_output=sampler_output, request_errors=(flags, reason)
    )

    output = pending.get_output()
    assert output.request_errors == expected
    assert output.sampled_token_ids == [[], [], [125]]


@pytest.mark.parametrize("compact_width", [1, 2])
@pytest.mark.cpu
def test_async_output_blocking_event_preserves_masks_and_aux_output(monkeypatch, compact_width) -> None:
    event_kwargs = []
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)

    def make_event(**kwargs):
        event_kwargs.append(kwargs)
        return _FakeEvent()

    monkeypatch.setattr(torch, "Event", make_event)
    masks = SamplingMaskTensors(
        token_ids=torch.tensor([[0, 2], [0, 0]], dtype=torch.int32)[:, :compact_width],
        packed_mask=torch.tensor([[5], [0]], dtype=torch.uint8),
        counts=torch.tensor([2, 0]),
        vocab_size=4,
    )
    sampler_output = SamplerOutput(
        torch.tensor([[2], [0]]), None, None, torch.tensor([1, 0]), torch.tensor([2, 0]), masks
    )
    copied: list[tuple[np.ndarray, np.ndarray]] = []

    class _FakePendingAuxOutput:
        def enqueue_cpu_copy(self, *, num_sampled, num_rejected) -> None:
            copied.append((num_sampled, num_rejected))

        def process_output(self) -> dict[str, AuxRequestOutput]:
            return {
                "decode": AuxRequestOutput(token_start=0, rows=np.array([[2, 3]], dtype=np.uint8)),
                "prefill": AuxRequestOutput(token_start=0, rows=np.array([[4, 5]], dtype=np.uint8)),
            }

    pending = _FakePendingAuxOutput()
    output = _async_output(
        req_ids=["decode", "prefill"],
        sampler_output=sampler_output,
        num_sampled_tokens=torch.tensor([1, 0]),
        copy_event=None,  # None → constructor builds the default blocking event
        pending_aux_output=pending,
    ).get_output()
    assert event_kwargs == [{"blocking": True}]  # blocking event by default
    assert output.sampled_token_ids == [[2], []]
    assert output.sampling_masks.to_nested_list() == [[0, 2], []]
    np.testing.assert_array_equal(output.sampling_masks.offsets, [0, 2, 2])
    np.testing.assert_array_equal(output.aux_output_connector_output["decode"].rows, [[2, 3]])
    np.testing.assert_array_equal(output.aux_output_connector_output["prefill"].rows, [[4, 5]])
    assert output.aux_output_connector_output["decode"].token_start == 0
    np.testing.assert_array_equal(output.sampling_masks.token_ids, [0, 2])
    assert len(copied) == 1
    np.testing.assert_array_equal(copied[0][0], [1, 0])
    np.testing.assert_array_equal(copied[0][1], [2, 0])


@pytest.mark.parametrize("has_audio", [False, True])
@pytest.mark.parametrize("include_hidden", [False, True])
@pytest.mark.cpu
def test_voxcpm2_streaming_output_owns_channels_and_finalizes_once(monkeypatch, has_audio, include_hidden) -> None:
    from vllm_omni.model_executor.models.voxcpm2.model_state import VoxCPM2AudioOutput

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    audio = torch.arange(8, dtype=torch.float32)
    input_batch = SimpleNamespace(
        query_start_loc_np=np.array([0, 3, 4]),
        num_scheduled_tokens=np.array([3, 1]),
        num_reqs=2,
        num_tokens_after_padding=4,
    )
    sampler_output = SamplerOutput(torch.tensor([[0], [1]]), None, None, torch.tensor([0, 1]), torch.tensor([0, 0]))
    finalizer = MagicMock(side_effect=lambda output: output)

    output = _async_output(
        req_ids=["prefill", "decode"],
        sampler_output=sampler_output,
        num_sampled_tokens=torch.tensor([0, 1]),
        text_hidden=torch.arange(8, dtype=torch.float32).reshape(4, 2) if include_hidden else None,
        multimodal_outputs={"voxcpm2_audio_pending": True},
        input_batch=input_batch,
        streaming_audio=VoxCPM2AudioOutput.packed(
            wav=audio if has_audio else torch.empty(0),
            lengths=torch.tensor([audio.numel()] if has_audio else [], dtype=torch.long),
            sample_rate=torch.tensor(48000),
            batch_rows=(1,) if has_audio else (),
            num_reqs=2,
        ),
        finalize_output=finalizer,
    ).get_output()

    finalizer.assert_called_once_with(output)
    assert output.sampled_token_ids == [[], [1]]
    assert output.pooler_output is None
    assert output.inter_stage_outputs is None
    if has_audio:
        assert output.multimodal_outputs[0] == {}
        assert set(output.multimodal_outputs[1]) == {"model_outputs", "sr"}
        torch.testing.assert_close(output.multimodal_outputs[1]["model_outputs"], audio)
    else:
        assert output.multimodal_outputs == [{}, {}]


@pytest.mark.parametrize("needs_history", [False, True])
@pytest.mark.parametrize(
    ("include_hidden", "async_scheduling"), [(None, False), (False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("engine_output_type", ["text", "latent"])
@pytest.mark.cpu
def test_last_pp_rank_orchestration_and_kv_resolver(
    monkeypatch, needs_history, include_hidden, async_scheduling, engine_output_type
) -> None:
    # Native prompt-logprob preparation otherwise pins memory using CUDA.
    monkeypatch.setattr("vllm.utils.torch_utils.PIN_MEMORY", False)
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    input_batch = SimpleNamespace(req_ids=["req"], num_reqs=1, seq_lens=torch.tensor([3]))
    input_batch.idx_mapping, input_batch.query_start_loc = torch.tensor([0]), torch.tensor([0, 1])
    input_batch.idx_mapping_np = np.array([0])
    input_batch.num_computed_prefill_tokens_np = np.array([0])
    input_batch.num_scheduled_tokens = np.array([3])
    input_batch.prefill_len_np = np.array([3])
    input_batch.query_start_loc_np = np.array([0, 3])
    state = SimpleNamespace(input_batch=input_batch, hidden_states=torch.zeros(1, 2))
    state.finished_req_ids, state.ec_connector_output = {"finished"}, None
    runner.execute_model_state = state
    runner._kv_extracted_req_ids = runner._last_aux_output = runner._last_multimodal_outputs = None
    runner.is_last_pp_rank, runner.pp_handler, runner.check_ep_fault = True, None, False
    runner.aux_output_connector = None
    runner.model_config = SimpleNamespace(async_chunk=False)
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(engine_output_type=engine_output_type), kv_transfer_config=None
    )
    text_hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    multimodal_outputs = {"codes": {"audio": torch.ones(3, 1)}}
    runner.model_state = SimpleNamespace(
        postprocess_model_output=MagicMock(return_value=(text_hidden, multimodal_outputs)),
        run_postprocess=MagicMock(),
    )
    runner.model_state.intermediate_buffer = SimpleNamespace(buffers={0: {"global_request_id": "global-req"}})
    runner.req_states = SimpleNamespace(req_id_to_index={"req": 0})
    runner.req_states.all_token_ids = SimpleNamespace(gpu=torch.tensor([[1]]))
    runner.req_states.num_computed_tokens = SimpleNamespace(gpu=torch.tensor([0]))
    runner.req_states.prompt_len = SimpleNamespace(np=np.array([3]), gpu=torch.tensor([3]))
    runner.main_stream = runner.output_copy_stream = MagicMock()
    runner.eplb = runner._finalize_native_data_plane_output = runner._reserve_native_data_plane_outputs = MagicMock()
    sampler_out = (SimpleNamespace(sampled_token_ids=torch.tensor([[2]])), MagicMock(), MagicMock())
    sampling_active = False

    @contextmanager
    def sampling_context(*, req_ids, num_output_tokens):
        nonlocal sampling_active
        assert needs_history and req_ids == ["req"]
        sampling_active = True
        yield
        sampling_active = False

    # Exercise the deferred structured-output branch in one existing matrix
    # case without doubling the full orchestration parametrization.
    requires_multimodal_postprocess = not needs_history and include_hidden is None and engine_output_type == "text"

    def compute_prompt_logits(hidden):
        return hidden

    runner.model = SimpleNamespace(
        compute_logits=lambda hidden: hidden,
        compute_prompt_logits=compute_prompt_logits,
        logitsprocs_need_output_token_ids=needs_history,
        postprocess_requires_multimodal_outputs=requires_multimodal_postprocess,
        omni_client_multimodal_output_keys=("nvc_function_token",),
    )
    if include_hidden is not None:
        runner.model.omni_pooler_payload_include_hidden = include_hidden
    runner.model.mrv2_sampling_context = sampling_context
    runner.sampler = None
    runner.speculator = None
    runner.num_speculative_steps = 0
    runner.sample = MagicMock(return_value=sampler_out)
    runner.sample.side_effect = lambda *_: sampler_out if sampling_active is needs_history else pytest.fail()
    logprobs_mock = MagicMock(side_effect=lambda *_: pytest.fail("inside ctx") if sampling_active else {})
    runner.prompt_logprobs_worker = PromptLogprobsWorker(1, torch.device("cpu"), logprobs_mode="raw_logits")
    runner.prompt_logprobs_worker.add_request(
        "req", 0, SamplingParams(prompt_logprob_token_ids=np.array([[1, 0], [1, 0]]))
    )
    runner.prompt_logprobs_worker.compute_prompt_logprobs = logprobs_mock
    runner.postprocess_sampled, connector_output = MagicMock(), object()

    def post_forward(finished_req_ids):
        runner.postprocess_sampled.assert_called_once()  # postprocess precedes kv_connector.post_forward
        assert finished_req_ids == {"finished"}
        return connector_output

    runner.kv_connector = SimpleNamespace(
        post_forward=MagicMock(side_effect=post_forward), add_kv_checksums=lambda output: output
    )
    mock_out = SimpleNamespace(copy_event=None)
    monkeypatch.setattr(omni_ar_model_runner, "OmniAsyncOutput", MagicMock(return_value=mock_out))

    draft_phase = None
    if engine_output_type == "latent" and not needs_history and include_hidden is not None:
        draft_phase = "prefill" if include_hidden else "decode"
    events = []
    if draft_phase:
        runner.model.early_duplex_sample = True
        runner.vllm_config.scheduler_config = SimpleNamespace(async_scheduling=async_scheduling)
        runner.num_speculative_steps = 4
        runner.vllm_config.parallel_config = SimpleNamespace(data_parallel_size=1)
        input_batch.is_prefilling_np = np.array([draft_phase == "prefill"])
        state.attn_metadata = state.slot_mappings_by_layer = state.aux_hidden_states = state.dp_sync_state = None
        state.num_spec_tokens_to_schedule = 4
        runner._propose_draft_tokens = lambda *args: events.append("draft")
        monkeypatch.setattr(
            omni_ar_model_runner.OmniGPUModelRunner, "take_draft_token_ids", lambda self: events.append("read")
        )

    runner._pending_duplex_draft = tuple(object() for _ in range(5))
    assert runner.sample_tokens(None) is mock_out
    if draft_phase:
        events.append("return")
        runner.take_draft_token_ids()
        assert events == (
            ["return", "draft", "read"]
            if draft_phase == "prefill" and not async_scheduling
            else ["draft", "return", "read"]
        )
        runner.take_draft_token_ids()
        assert events.count("draft") == 1
    assert runner._pending_duplex_draft is None
    assert logprobs_mock.call_args.args[0] is compute_prompt_logits
    if requires_multimodal_postprocess:
        runner.model_state.run_postprocess.assert_called_once_with(text_hidden, input_batch, multimodal_outputs)
    else:
        runner.model_state.run_postprocess.assert_not_called()
    kwargs = omni_ar_model_runner.OmniAsyncOutput.call_args.kwargs
    if engine_output_type != "text" and include_hidden is not False:
        assert kwargs["text_hidden"] is text_hidden
    else:
        assert kwargs["text_hidden"] is None
    # The output-only policy must never remove the hidden states used to sample.
    assert runner.sample.call_args.args[0] is text_hidden
    assert kwargs["client_output_keys"] == ("nvc_function_token",)
    # Declared client keys reach OmniAsyncOutput from text stages too.
    assert kwargs["multimodal_outputs"] is multimodal_outputs
    assert kwargs["input_batch"] is input_batch
    built = kwargs["model_runner_output"]
    assert built.kv_connector_output is connector_output
    torch.testing.assert_close(built.prompt_token_id_logprobs_dict["req"], torch.tensor([[2.0, 1.0], [4.0, 3.0]]))
    assert runner._resolve_global_request_id("req") == "global-req"  # from the intermediate buffer
    assert runner._resolve_global_request_id("unknown") == "unknown"  # fallback to the local id


@pytest.mark.parametrize(
    "sampling_mode", ["grid", "grid_draft", "grid_adaptive_trimmed", "grid_adaptive_redistributed"]
)
@pytest.mark.cpu
def test_last_pp_rank_grid_sampling_metadata(monkeypatch, mocker, sampling_mode) -> None:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    adaptive = sampling_mode.startswith("grid_adaptive")
    req_ids = ["req", "image-a", "image-b"] if adaptive else ["req"]
    prompt_lens = np.array([3, 5, 7] if adaptive else [3])
    query_start_loc = [0, 3, 7, 9] if adaptive else [0, 3]
    input_batch = mocker.Mock(
        spec=InputBatch,
        req_ids=req_ids,
        num_reqs=len(req_ids),
        idx_mapping=torch.arange(len(req_ids)),
        query_start_loc=torch.tensor(query_start_loc),
        seq_lens=torch.tensor([3, 9, 12] if adaptive else [3]),
        num_draft_tokens=0,
    )
    expected_lengths = [0]
    expected_row_counts = None
    if adaptive:
        input_batch.num_draft_tokens = 4
        input_batch.positions = torch.tensor([0, 1, 2, 5, 6, 7, 8, 10, 11])
        input_batch.logits_indices = torch.arange(2, 9)
        input_batch.expanded_idx_mapping = torch.tensor([0, 1, 1, 1, 1, 2, 2])
        input_batch.cu_num_logits = torch.tensor([0, 1, 5, 7])
        # The CPU estimate can overcount or place the boundary at the wrong row.
        input_batch.cu_num_logits_np = np.array(
            [0, 1, 5, 9] if sampling_mode == "grid_adaptive_trimmed" else [0, 1, 4, 7]
        )
        input_batch.num_admitted_draft_tokens = None
        expected_lengths, expected_row_counts = [0, 1, 2, 3, 4, 4, 5], [1, 4, 2]
    elif sampling_mode == "grid_draft":
        input_batch.num_draft_tokens = 1
        input_batch.seq_lens = torch.tensor([7])
        input_batch.positions = torch.tensor([4, 5, 6])
        input_batch.logits_indices = torch.tensor([1, 2])
        input_batch.expanded_idx_mapping = torch.tensor([0, 0])
        input_batch.cu_num_logits = torch.tensor([0, 2])
        input_batch.cu_num_logits_np = np.array([0, 2])
        input_batch.num_admitted_draft_tokens = None
        expected_lengths, expected_row_counts = [3, 4], [2]

    hidden = torch.zeros(query_start_loc[-1], 2)
    runtime_infos = [{"req_id": req_id, "omni_task": ["t2i"]} for req_id in req_ids]
    gather = mocker.Mock(return_value=runtime_infos)
    calls = []

    @contextmanager
    def sampling_context(*, req_ids, num_output_tokens, runtime_additional_information, **kwargs):
        assert req_ids == input_batch.req_ids
        assert runtime_additional_information is runtime_infos
        assert num_output_tokens.tolist() == expected_lengths
        expected_kwargs = {} if expected_row_counts is None else {"num_logits_per_req": expected_row_counts}
        assert kwargs == expected_kwargs
        calls.append("enter")
        yield
        calls.append("exit")

    def sample(*_):
        calls.append("sample")
        tokens = SimpleNamespace(sampled_token_ids=torch.full((len(req_ids), 1), 2))
        return tokens, torch.ones(len(req_ids), dtype=torch.int32), torch.zeros(len(req_ids), dtype=torch.int32)

    def compute_prompt_logprobs(*_):
        calls.append("prompt_logprobs")
        return {}

    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.execute_model_state = SimpleNamespace(
        input_batch=input_batch, hidden_states=hidden, finished_req_ids=set(), ec_connector_output=None
    )
    runner._kv_extracted_req_ids = runner._last_aux_output = runner._last_multimodal_outputs = None
    runner.is_last_pp_rank, runner.pp_handler, runner.check_ep_fault = True, None, False
    runner.aux_output_connector = None
    runner.model_config = SimpleNamespace(async_chunk=False)
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(engine_output_type="latent"), kv_transfer_config=None
    )
    runner.model = SimpleNamespace(
        compute_logits=lambda hidden: hidden,
        mrv2_sampling_needs_runtime_info=True,
        mrv2_sampling_context=sampling_context,
    )
    runner.model_state = SimpleNamespace(
        postprocess_model_output=lambda *_: (hidden, {}),
        intermediate_buffer=SimpleNamespace(gather=gather),
    )
    runner.req_states = SimpleNamespace(
        prompt_len=SimpleNamespace(np=prompt_lens, gpu=torch.from_numpy(prompt_lens)),
        all_token_ids=SimpleNamespace(gpu=torch.ones(len(req_ids), 1, dtype=torch.long)),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(len(req_ids), dtype=torch.long)),
    )
    runner.main_stream = runner.output_copy_stream = mocker.Mock()
    runner.eplb = runner._finalize_native_data_plane_output = runner._reserve_native_data_plane_outputs = mocker.Mock()
    runner.sampler = runner.speculator = None
    runner.num_speculative_steps = 0
    runner.sample = sample
    runner.prompt_logprobs_worker = SimpleNamespace(
        compute_prompt_logprobs=compute_prompt_logprobs, compute_prompt_token_id_logprobs=lambda *_: {}
    )
    runner.postprocess_sampled = mocker.Mock()
    runner.kv_connector = SimpleNamespace(post_forward=mocker.Mock(), add_kv_checksums=lambda output: output)
    monkeypatch.setattr(omni_ar_model_runner, "OmniAsyncOutput", lambda **_: SimpleNamespace(copy_event=None))

    runner.sample_tokens(None)

    gather.assert_called_once_with(input_batch)
    assert calls == ["enter", "sample", "exit", "prompt_logprobs"]


@pytest.fixture
def two_request_ar_runner(monkeypatch):
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    input_batch = SimpleNamespace(req_ids=["a", "b"], num_reqs=2, seq_lens=torch.tensor([5, 9]))
    input_batch.idx_mapping, input_batch.query_start_loc = torch.tensor([1, 0]), torch.tensor([0, 4, 8])
    hidden, aux = torch.zeros(8, 2), [torch.ones(8, 2), torch.full((8, 2), 2.0)]
    runner.execute_model_state = SimpleNamespace(
        input_batch=input_batch,
        hidden_states=hidden,
        finished_req_ids=set(),
        ec_connector_output=None,
        attn_metadata="attn",
        slot_mappings_by_layer="slots",
        aux_hidden_states=aux,
        dp_sync_state=None,
    )
    runner._kv_extracted_req_ids = runner._last_aux_output = runner._last_multimodal_outputs = None
    runner.is_last_pp_rank, runner.pp_handler, runner.check_ep_fault = True, None, False
    runner.aux_output_connector = None
    runner.model_config = SimpleNamespace(async_chunk=False)
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(engine_output_type="text"), kv_transfer_config=None
    )
    runner.model = SimpleNamespace(compute_logits=lambda h: h)
    runner.model_state = SimpleNamespace(
        postprocess_model_output=MagicMock(return_value=(hidden, None)), supports_mm_inputs=False
    )
    runner.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.zeros(2, 9)),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(2)),
        prompt_len=SimpleNamespace(np=np.array([2, 2]), gpu=torch.tensor([2, 2])),
        draft_tokens=torch.zeros(2, 3, dtype=torch.long),
        last_sampled_tokens="last",
        next_prefill_tokens="next",
    )
    runner.main_stream = runner.output_copy_stream = MagicMock()
    runner.eplb = runner._finalize_native_data_plane_output = runner._reserve_native_data_plane_outputs = MagicMock()
    num_sampled, num_rejected = torch.tensor([3, 1]), torch.tensor([0, 2])
    runner.sample = MagicMock(
        return_value=(SimpleNamespace(sampled_token_ids=torch.zeros(2, 4, dtype=torch.long)), num_sampled, num_rejected)
    )
    runner.prompt_logprobs_worker = SimpleNamespace(
        compute_prompt_logprobs=MagicMock(return_value={}),
        compute_prompt_token_id_logprobs=MagicMock(return_value={}),
    )
    runner.num_speculative_steps = 0
    runner.speculator = None
    runner.kv_connector = SimpleNamespace(
        post_forward=MagicMock(), requires_step_completion=False, add_kv_checksums=lambda output: output
    )
    runner.postprocess_sampled = MagicMock()
    monkeypatch.setattr(
        omni_ar_model_runner, "OmniAsyncOutput", MagicMock(return_value=SimpleNamespace(copy_event=None))
    )
    return runner


@pytest.mark.cpu
def test_sample_tokens_publishes_capture_in_batch_order_for_one_step(two_request_ar_runner) -> None:
    from vllm_omni.protocol.duplex.action_records import build_unit_payload, encode_unit_payload
    from vllm_omni.worker.omni_sampler import OmniSampler, OmniSamplingOutput

    runner = two_request_ar_runner
    state = runner.execute_model_state
    entry = build_unit_payload(
        session_id="s",
        stage_id=0,
        unit_index=1,
        seq=1,
        epoch=0,
        token_ids=[11],
        logprobs=[-0.25],
        action_kinds=["sampled"],
    )
    runner.sampler = MagicMock(spec=OmniSampler)
    runner.sampler.sample_step.side_effect = [
        OmniSamplingOutput(*runner.sample.return_value, action_capture={"b": entry}),
        OmniSamplingOutput(*runner.sample.return_value),
    ]

    runner.sample_tokens(None)
    first = omni_ar_model_runner.OmniAsyncOutput.call_args.kwargs["model_runner_output"]
    assert first.req_ids == ["a", "b"]
    assert first.action_capture_payloads == [None, encode_unit_payload(entry)]
    assert first.action_capture_expected == [False, True]

    runner.execute_model_state = state
    runner.sample_tokens(None)
    second = omni_ar_model_runner.OmniAsyncOutput.call_args.kwargs["model_runner_output"]
    assert second.action_capture_payloads is None
    assert second.action_capture_expected is None


@pytest.mark.parametrize("num_spec_tokens", [3, 2])
@pytest.mark.parametrize("requires_step_completion", [False, True])
@pytest.mark.cpu
def test_sample_tokens_drafts_from_target_layers_after_postprocess(
    monkeypatch, two_request_ar_runner, num_spec_tokens, requires_step_completion
) -> None:
    """MRv2 AR stages propose the next drafts from this step's target layers."""
    runner = two_request_ar_runner
    state = runner.execute_model_state
    state.num_spec_tokens_to_schedule = num_spec_tokens
    input_batch, hidden, aux = state.input_batch, state.hidden_states, state.aux_hidden_states
    _, num_sampled, num_rejected = runner.sample.return_value
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu="target_temp"),
            draft_temperature=SimpleNamespace(gpu="draft_temp"),
            seeds=SimpleNamespace(gpu="seeds"),
        )
    )
    order = []
    runner.postprocess_sampled = MagicMock(side_effect=lambda *_: order.append("postprocess"))
    runner.kv_connector = SimpleNamespace(
        post_forward=MagicMock(side_effect=lambda _: order.append("kv")),
        requires_step_completion=requires_step_completion,
        add_kv_checksums=MagicMock(side_effect=lambda output: output),
    )
    runner.num_speculative_steps = 3
    runner._draft_workspace_lane = 1
    runner.adaptive_verification = None
    runner.draft_tokens_handler = MagicMock()
    runner.speculator = MagicMock(spec=["propose", "supports_mm_inputs"])
    runner.speculator.supports_mm_inputs = False

    def propose(*_args, **_kwargs):
        order.append("propose")
        return torch.tensor([[7, 8, 9], [4, 5, 6]])

    runner.speculator.propose.side_effect = propose
    mock_out = SimpleNamespace(copy_event=None, wait_for_stream=MagicMock())
    monkeypatch.setattr(omni_ar_model_runner, "OmniAsyncOutput", MagicMock(return_value=mock_out))

    assert runner.sample_tokens(None) is mock_out
    # The KV connector's checksum gate sees the finalized output.
    runner.kv_connector.add_kv_checksums.assert_called_once_with(mock_out)

    assert order == ["postprocess", "propose", "kv"]
    # A KV producer/receiver must not see this step's output before the
    # drafter's KV writes; the output waits only when the connector asks for it.
    if requires_step_completion:
        mock_out.wait_for_stream.assert_called_once_with(runner.main_stream)
    else:
        mock_out.wait_for_stream.assert_not_called()
    args, kwargs = runner.speculator.propose.call_args
    assert args[:5] == (input_batch, "attn", "slots", hidden, aux)
    assert args[5] is num_sampled and args[6] is num_rejected
    assert args[7:] == ("last", "next", "draft_temp", "seeds")
    assert kwargs["num_speculative_tokens"] == num_spec_tokens
    assert kwargs["mm_inputs"] is None
    # Rows follow idx_mapping; drafts past this step's width are disabled.
    expected = torch.tensor([[4, 5, 6], [7, 8, 9]])
    expected[:, num_spec_tokens:] = -1
    torch.testing.assert_close(runner.req_states.draft_tokens, expected)
    batch, handed = runner.draft_tokens_handler.set_draft_tokens.call_args.args
    assert batch is input_batch
    torch.testing.assert_close(handed, expected[[1, 0], :num_spec_tokens])


@pytest.mark.parametrize(
    "steps,last_rank,has_verifier",
    [
        (0, True, False),
        (7, False, False),
        (7, True, True),
        (7, True, False),
        (0, True, None),
        (7, False, None),
        (7, True, None),
    ],
)
def test_speculative_load_requires_verifier_only_on_final_rank(monkeypatch, steps, last_rank, has_verifier):
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    calls = []

    def load(self, *args, **kwargs):
        calls.append((args, kwargs))
        self.num_speculative_steps = steps
        self.is_last_pp_rank = last_rank
        if has_verifier is not None:
            self.rejection_sampler = object() if has_verifier else None

    monkeypatch.setattr(omni_ar_model_runner.OmniGPUModelRunner, "load_model", load)
    if steps and last_rank and has_verifier is None:
        # Missing base-runner state is an API-contract violation, not a disabled verifier.
        with pytest.raises(AttributeError, match="rejection_sampler"):
            runner.load_model(load_dummy_weights=True)
    elif steps and last_rank and not has_verifier:
        with pytest.raises(ValueError, match="requires a rejection sampler"):
            runner.load_model(load_dummy_weights=True)
    else:
        runner.load_model(load_dummy_weights=True)
    assert calls == [((), {"load_dummy_weights": True})]


@pytest.mark.parametrize("scheduled", [0, 3, 7])
def test_speculative_proposal_preserves_aux_and_publishes_scheduled_drafts(monkeypatch, scheduled):
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.num_speculative_steps = 7
    runner._draft_workspace_lane = object()
    runner.model = object()
    runner.pp_handler = None
    runner.adaptive_verification = None
    proposed = torch.arange(14).reshape(2, 7)
    runner.speculator = SimpleNamespace(propose=MagicMock(return_value=proposed.clone()))
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=torch.ones(3)),
            draft_temperature=SimpleNamespace(gpu=torch.ones(3)),
            seeds=SimpleNamespace(gpu=torch.zeros(3)),
        )
    )
    runner.req_states = SimpleNamespace(
        draft_tokens=torch.full((3, 7), -9), last_sampled_tokens=object(), next_prefill_tokens=object()
    )
    runner.draft_tokens_handler = SimpleNamespace(set_draft_tokens=MagicMock())
    batch = SimpleNamespace(idx_mapping=torch.tensor([2, 0]))
    aux = [torch.ones(4, 2) for _ in range(3)]
    state = omni_ar_model_runner.DraftInputs(
        num_spec_tokens=scheduled,
        hidden_states=torch.zeros(4, 2),
        aux_hidden_states=aux,
        attn_metadata=object(),
        slot_mappings_by_layer=object(),
        dp_sync_state=None,
    )
    monkeypatch.setattr(omni_ar_model_runner, "use_workspace_lane", lambda lane: nullcontext())
    monkeypatch.setattr(omni_ar_model_runner, "get_drafter_hidden_states", lambda model, hidden: hidden)
    accepted, rejected = torch.tensor([2, 3]), torch.tensor([5, 4])
    runner._propose_draft_tokens(batch, state, accepted, rejected, None)
    args = runner.speculator.propose.call_args.args
    assert args[0] is batch and args[3] is state.hidden_states and args[4] is aux
    assert args[5] is accepted and args[6] is rejected
    expected = proposed.clone()
    expected[:, scheduled:] = -1
    torch.testing.assert_close(runner.req_states.draft_tokens[batch.idx_mapping], expected)
    assert (runner.req_states.draft_tokens[1] == -9).all()
    published_batch, published = runner.draft_tokens_handler.set_draft_tokens.call_args.args
    assert published_batch is batch
    torch.testing.assert_close(published, expected[:, :scheduled])


@pytest.mark.cpu
def test_async_output_preserves_fixed_token_scores_on_host(monkeypatch) -> None:
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    scores = torch.tensor([[-0.5, -1.5], [-0.2, -2.2]])
    mro = omni_ar_model_runner.OmniModelRunnerOutput(
        req_ids=["req-0"],
        sampled_token_ids=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={"req-0": scores},
    )
    output = _async_output(model_runner_output=mro).get_output()
    assert output.prompt_token_id_logprobs_dict["req-0"].device.type == "cpu"
    torch.testing.assert_close(output.prompt_token_id_logprobs_dict["req-0"], scores)


@pytest.mark.cpu
def test_async_mm_snapshot_owns_output_until_copy_finishes() -> None:
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.model_config = SimpleNamespace(async_chunk=True)
    runner.model = SimpleNamespace()
    runner._async_mm_snapshot_slots, runner._async_mm_snapshot_events = [{}], [None]
    runner._async_mm_snapshot_pending, runner._async_mm_snapshot_cursor = [False], 0
    runner._last_multimodal_snapshot_slot = None
    waited: list[object] = []
    runner.main_stream = SimpleNamespace(wait_event=waited.append)
    source = torch.tensor([[7, 8]], dtype=torch.long)

    snapshot = runner._retain_multimodal_outputs({"codes": {"audio": source}})
    source.fill_(99)

    # Snapshot owns the data (graph replay cannot overwrite it)...
    snap = snapshot["codes"]["audio"]
    assert snap.tolist() == [[7, 8]] and snap.data_ptr() != source.data_ptr()
    assert runner._last_multimodal_snapshot_slot == 0
    # ...and slot reuse waits for the previous D2H copy event.
    runner._release_multimodal_snapshot(0, copy_event := object())
    runner._retain_multimodal_outputs({"codes": {"audio": torch.zeros(1, 2)}})
    assert waited == [copy_event]


@pytest.mark.cpu
def test_producer_snapshot_is_not_repacked() -> None:
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.model_config = SimpleNamespace(async_chunk=True)
    runner.model = SimpleNamespace()
    runner._async_mm_snapshot_slots, runner._async_mm_snapshot_events = [{}], [None]
    runner._async_mm_snapshot_pending, runner._async_mm_snapshot_cursor = [False], 0
    runner._last_multimodal_snapshot_slot = None
    source = torch.tensor([[7, 8]], dtype=torch.float32)
    snapshot = pack_output_snapshot({"audio": source}, {}, max_buckets=1)
    assert isinstance(snapshot, PackedOutputSnapshot)

    retained = runner._retain_multimodal_outputs(snapshot)

    assert retained is snapshot
    assert runner._last_multimodal_snapshot_slot is None
    assert runner._async_mm_snapshot_pending == [False]


@pytest.mark.cpu
def test_fresh_per_step_outputs_are_not_repacked() -> None:
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner.model_config = SimpleNamespace(async_chunk=True)
    runner.model = SimpleNamespace(mm_outputs_fresh_per_step=True)
    runner._last_multimodal_snapshot_slot = None
    outputs = {"model_outputs": torch.ones(2, 4)}

    assert runner._retain_multimodal_outputs(outputs) is outputs
    assert runner._last_multimodal_snapshot_slot is None


@pytest.mark.cpu
def test_variable_length_snapshots_reuse_capacity_without_retaining_every_prefill() -> None:
    """A long multimodal workload must retain four peaks, not every shape."""
    runner = object.__new__(OmniARModelRunner)
    runner.model_config = SimpleNamespace(async_chunk=True)
    runner.model = SimpleNamespace()
    runner.main_stream = MagicMock()
    runner._async_mm_snapshot_slots = [{} for _ in range(4)]
    runner._async_mm_snapshot_events = [None] * 4
    runner._async_mm_snapshot_pending = [False] * 4
    runner._async_mm_snapshot_cursor = 0
    runner._last_multimodal_snapshot_slot = None
    published = []
    # Revisit smaller prefills after growth, as well as decode-sized outputs.
    lengths = list(range(32, 96)) + [1, 32, 8, 64] * 4
    for step, length in enumerate(lengths):
        source = torch.full((length, 16), float(step))
        snapshot = runner._retain_multimodal_outputs({"hidden_states": {"layers": {0: source, 24: source}}})
        published.append(snapshot.copy_to_cpu(lambda tensor: tensor.clone()))
        runner._release_multimodal_snapshot(runner._last_multimodal_snapshot_slot, object())
        source.fill_(-1)

    retained = sum(t.numel() for slot in runner._async_mm_snapshot_slots for t in slot.values())
    assert retained <= 4 * max(lengths) * 16 * 2
    for step, (length, host) in enumerate(zip(lengths, published)):
        assert host["hidden_states"]["layers"][0].shape == (length, 16)
        assert torch.all(host["hidden_states"]["layers"][0] == step)


@pytest.mark.cpu
def test_snapshot_slots_bounded_by_shape_and_packed_grouping_isolation(monkeypatch) -> None:
    slot: dict[tuple[Any, ...], torch.Tensor] = {}
    omni_ar_model_runner._copy_mm_to_snapshot_slot(torch.ones(1, 2), slot)
    omni_ar_model_runner._copy_mm_to_snapshot_slot(torch.ones(4, 2), slot)
    assert len(slot) == 2  # separate shapes do not share a buffer
    monkeypatch.setattr(omni_ar_model_runner, "_ASYNC_MM_SNAPSHOT_MAX_BUCKETS_PER_SLOT", 1)
    bounded: dict[tuple[Any, ...], torch.Tensor] = {}
    kept = omni_ar_model_runner._copy_mm_to_snapshot_slot(torch.ones(2, 2), bounded)
    overflow = omni_ar_model_runner._copy_mm_to_snapshot_slot(torch.ones(5, 2), bounded)
    assert len(bounded) == 1 and overflow.data_ptr() != kept.data_ptr()  # overflow clones without evicting

    source = torch.arange(12, dtype=torch.int64).view(3, 4).t()
    payload = {"noncontiguous": source, "nested": [torch.tensor(7), (torch.tensor([1.5]),)], "meta": "ok"}
    pack_slot: dict[tuple[Any, ...], torch.Tensor] = {}
    snapshot = pack_output_snapshot(payload, pack_slot, max_buckets=4)
    source.fill_(99)  # ownership: snapshot keeps pre-mutation values
    copies = []

    def copy(tensor):
        copies.append(tensor.numel())
        return tensor.clone()

    host = snapshot.copy_to_cpu(copy)
    assert len(copies) == 2  # grouped by dtype (int64, float32), not tensor count
    assert host["noncontiguous"].tolist() == torch.arange(12).view(3, 4).t().tolist()
    assert host["nested"][0].item() == 7 and isinstance(host["nested"][1], tuple) and host["meta"] == "ok"
    pack_output_snapshot(payload, pack_slot, max_buckets=4)
    assert host["noncontiguous"][0, 0].item() == 0  # repacking must not corrupt published host data


@pytest.mark.parametrize("need_pooler,async_chunk", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.cpu
def test_guard_graph_replay_for_pooler_copy(need_pooler, async_chunk) -> None:
    main_stream = MagicMock()
    omni_ar_model_runner._guard_graph_replay_for_pooler_copy(
        main_stream, object(), need_pooler=need_pooler, async_chunk=async_chunk
    )
    # Non-async pooler copies must gate the next graph replay on the copy event.
    assert main_stream.wait_event.call_count == (1 if need_pooler and not async_chunk else 0)


@pytest.mark.cpu
def test_async_chunk_output_publishes_model_declared_client_keys(monkeypatch) -> None:
    # Regression for #11146: the MRv2 async-chunk split sent Nemotron
    # VoiceChat's function-call tokens only to the next stage.
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    batch = SimpleNamespace(
        query_start_loc_np=np.array([0, 2, 3]),
        num_scheduled_tokens=np.array([2, 1]),
        num_reqs=2,
        num_tokens_after_padding=4,
    )
    codes = torch.arange(4).reshape(4, 1)
    mm = {"codes": {"audio": codes}, "nvc_function_token": [torch.tensor([20]), torch.empty(0, dtype=torch.long)]}

    def output(client_output_keys):
        return _async_output(
            req_ids=("call", "idle"),
            sampler_output=SamplerOutput(
                torch.tensor([[1], [2]]), None, None, torch.tensor([1, 1]), torch.tensor([0, 0])
            ),
            input_batch=batch,
            multimodal_outputs=mm,
            async_chunk=True,
            partition_async_payload=True,
            client_output_keys=client_output_keys,
        ).get_output()

    assert output(()).multimodal_outputs is None
    result = output(("nvc_function_token",))
    assert [payload["nvc_function_token"].tolist() for payload in result.multimodal_outputs] == [[20], []]
    assert all(set(payload) == {"nvc_function_token"} for payload in result.multimodal_outputs)
    # The declared key stays on the inter-stage channel beside the codes.
    assert [payload["nvc_function_token"].tolist() for payload in result.inter_stage_outputs] == [[20], []]
    assert torch.equal(result.inter_stage_outputs[0]["codes.audio"], codes[0:2])
    assert torch.equal(result.inter_stage_outputs[1]["codes.audio"], codes[2:3])


@pytest.mark.cpu
@pytest.mark.parametrize("async_chunk", [False, True])
def test_text_stage_output_publishes_only_declared_client_keys(monkeypatch, async_chunk) -> None:
    # V1 let text stages publish declared keys; nothing else may leave a text stage.
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    batch = SimpleNamespace(
        query_start_loc_np=np.array([0, 2, 3]),
        num_scheduled_tokens=np.array([2, 1]),
        num_reqs=2,
        num_tokens_after_padding=3,
        num_computed_tokens_np=np.array([0, 4]),
    )
    mm = {
        "audio": torch.zeros(3, 2),
        "codes": {"audio": torch.zeros(3, 1)},
        "nvc_function_token": [torch.tensor([20]), torch.empty(0, dtype=torch.long)],
    }

    def output(client_output_keys):
        return _async_output(
            req_ids=("call", "idle"),
            sampler_output=SamplerOutput(
                torch.tensor([[1], [2]]), None, None, torch.tensor([1, 1]), torch.tensor([0, 0])
            ),
            input_batch=batch,
            multimodal_outputs=mm,
            async_chunk=async_chunk,
            engine_output_type="text",
            client_output_keys=client_output_keys,
        ).get_output()

    result = output(("nvc_function_token",))
    assert [payload["nvc_function_token"].tolist() for payload in result.multimodal_outputs] == [[20], []]
    assert all(set(payload) == {"nvc_function_token"} for payload in result.multimodal_outputs)
    assert result.pooler_output is None and result.inter_stage_outputs is None
    assert result.full_payload_token_ranges is None
    assert output(("absent",)).multimodal_outputs is None


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("keys", "error"),
    [(["nvc_function_token"], TypeError), (("",), TypeError), ((1,), TypeError), (("a", "a"), ValueError)],
)
def test_client_multimodal_output_keys_rejects_malformed_declarations(keys, error) -> None:
    read_keys = omni_ar_model_runner._client_multimodal_output_keys
    assert read_keys(object()) == ()
    assert read_keys(SimpleNamespace(omni_client_multimodal_output_keys=("a", "b"))) == ("a", "b")
    with pytest.raises(error):
        read_keys(SimpleNamespace(omni_client_multimodal_output_keys=keys))


@pytest.mark.cpu
def test_build_async_chunk_outputs_slices_padded_axis_and_splits_channels() -> None:
    # Graph-padded batch: padded_total_tokens > total_tokens; slice by the real token axis.
    padded_codes = torch.arange(16, dtype=torch.long).reshape(8, 2)
    build = OmniARModelRunner._build_async_chunk_outputs_from_mm
    inter_stage, client = build({"codes": {"audio": padded_codes}}, np.array([0, 1, 2]), np.array([1, 1]), 2, 2, 8)
    assert client is None
    assert torch.equal(inter_stage[0]["codes.audio"], padded_codes[0:1])
    assert torch.equal(inter_stage[1]["codes.audio"], padded_codes[1:2])

    codes, audio = torch.arange(16, dtype=torch.long).reshape(4, 4), torch.randn(4, 8)
    req_codes = [torch.arange(16 * i, 16 * (i + 1), dtype=torch.long).reshape(1, 16) for i in range(2)]
    inter_stage, client = build(
        {"codes": {"audio": codes}, "audio": audio}, np.array([0, 2, 4]), np.array([2, 2]), 2, 4
    )
    assert "hidden" not in inter_stage[0] and torch.equal(client[1]["audio"], audio[2:])  # channel split
    assert torch.equal(inter_stage[1]["codes.audio"], codes[2:])  # inter-stage channel
    # Per-request code lists pass through unsliced.
    inter_stage, client = build({"codes": {"audio": req_codes}}, np.array([0, 1, 2]), np.array([1, 1]), 2, 2)
    assert client is None and torch.equal(inter_stage[0]["codes.audio"], req_codes[0])


@pytest.mark.cpu
def test_async_output_preserves_declared_client_side_channel(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    function_tokens = [torch.tensor([20]), torch.tensor([21])]
    acknowledgements = [torch.tensor([3]), torch.tensor([5])]
    fast_paths = [torch.tensor([1]), torch.tensor([0])]
    output = _async_output(
        req_ids=("one", "other"),
        sampler_output=SamplerOutput(
            torch.tensor([[1], [2]]), None, None, torch.ones(2, dtype=torch.int32), torch.zeros(2, dtype=torch.int32)
        ),
        input_batch=SimpleNamespace(
            num_reqs=2,
            query_start_loc_np=np.array([0, 2, 3]),
            num_scheduled_tokens=np.array([2, 1]),
            num_tokens_after_padding=4,
        ),
        multimodal_outputs={
            "nvc_function_token": function_tokens,
            "nvc_function_response_consumed_generation": acknowledgements,
            "nvc_function_fast_path": fast_paths,
            "codes": {"audio": torch.arange(4).reshape(4, 1)},
        },
        async_chunk=True,
        client_output_keys=(
            "nvc_function_token",
            "nvc_function_response_consumed_generation",
            "nvc_function_fast_path",
        ),
    ).get_output()

    for index in range(2):
        client = output.multimodal_outputs[index]
        inter = output.inter_stage_outputs[index]
        assert set(client) == {
            "nvc_function_token",
            "nvc_function_response_consumed_generation",
            "nvc_function_fast_path",
        }
        torch.testing.assert_close(client["nvc_function_token"], function_tokens[index])
        torch.testing.assert_close(client["nvc_function_response_consumed_generation"], acknowledgements[index])
        torch.testing.assert_close(client["nvc_function_fast_path"], fast_paths[index])
        torch.testing.assert_close(inter["nvc_function_token"], function_tokens[index])
        assert "codes.audio" in inter


@pytest.mark.cpu
def test_scheduler_dflash_payload_preserves_prefill_and_committed_decode_rows(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni.speculative_payload import (
        apply_speculative_payload,
        finalize_speculative_payload,
        prepare_speculative_payload,
    )

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    rows = torch.arange(5).reshape(5, 1)
    batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=np.array([0, 2, 5]),
        num_scheduled_tokens=np.array([2, 3]),
        num_tokens_after_padding=5,
    )
    sampled = torch.tensor([[11, -1, -1], [23, 29, -1]])
    staged = prepare_speculative_payload(
        multimodal_outputs={"hidden_states": {"layers": {0: rows, 24: rows + 100}}},
        req_ids=["prefill", "decode"],
        speculative_request_ids=set(),
        invalid_req_indices=(),
        sampled_token_ids=sampled,
        input_token_ids=torch.tensor([1, 2, 19, 23, 99]),
        input_positions=torch.tensor([0, 1, 2, 3, 4]),
        query_start_loc=batch.query_start_loc_np,
        prompt_lens=[2, 2],
        vocab_size=100,
        consumed_input_span=False,
        embed_input_ids=lambda ids: ids.unsqueeze(1),
    )

    def finalize(snapshot, _):
        return finalize_speculative_payload(snapshot)

    output = _async_output(
        req_ids=("prefill", "decode"),
        sampler_output=SamplerOutput(sampled, None, None, torch.tensor([1, 2]), torch.tensor([0, 1])),
        num_sampled_tokens=torch.tensor([1, 2]),
        num_rejected_tokens=torch.tensor([0, 1]),
        input_batch=batch,
        multimodal_outputs=staged,
        async_chunk=True,
        finalize_multimodal=finalize,
        finalize_pooler_payload=apply_speculative_payload,
    ).get_output()
    prefill, decode = output.inter_stage_outputs
    assert prefill["hidden_states.layer_0"].flatten().tolist() == [0, 1]
    assert prefill["hidden_states.layer_24"].flatten().tolist() == [100, 101]
    assert decode["hidden_states.layer_0"].flatten().tolist() == [19, 23, 29]
    assert decode["ids.output"] == [19, 23, 29]
    assert decode["meta.committed_token_count"] == 3
    assert "hidden_states.layer_24" not in decode
    assert "_thinker_speculative_payload" not in prefill and "_thinker_speculative_payload" not in decode


@pytest.mark.parametrize("include_hidden", [False, True])
@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize(
    "hidden_padded,codes_padded",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["unpadded", "hidden_padded", "codes_padded", "both_padded"],
)
@pytest.mark.parametrize("lengths", [(1, 1, 1), (3, 1, 1)], ids=["decode", "mixed_prefill_decode"])
@pytest.mark.cpu
def test_async_output_slices_request_payloads_with_graph_padding(
    monkeypatch, mocker, async_chunk, hidden_padded, codes_padded, lengths, include_hidden
):
    """Sync and async transfers must exclude other requests and graph padding."""
    from vllm.v1.worker.gpu.input_batch import InputBatch

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    total = sum(lengths)
    padded_total = 8 if hidden_padded or codes_padded else total
    offsets = np.cumsum([0, *lengths])
    hidden_rows = padded_total if hidden_padded else total
    code_rows = padded_total if codes_padded else total
    hidden = torch.arange(hidden_rows * 4, dtype=torch.float32).reshape(hidden_rows, 4)
    codes = torch.arange(code_rows * 16).reshape(code_rows, 16)
    # Reference frames are request-local, even if their length matches the
    # padded token count. They must not be sliced along the batch token axis.
    refs = [torch.arange(padded_total * 16).reshape(padded_total, 16), torch.empty(0), torch.empty(0)]
    batch = mocker.Mock(spec=InputBatch)
    batch.query_start_loc_np = offsets
    batch.num_scheduled_tokens = np.array(lengths)
    batch.num_reqs = len(lengths)
    batch.num_tokens_after_padding = padded_total
    # Real InputBatch field (upstream default: zeros); the async output slices
    # it into _num_computed_tokens_np on non-async-chunk paths.
    batch.num_computed_tokens_np = np.zeros(len(lengths), dtype=np.int32)
    output = _async_output(
        req_ids=[f"req-{i}" for i in range(len(lengths))],
        sampler_output=SamplerOutput(
            torch.ones(len(lengths), 1, dtype=torch.long),
            None,
            None,
            torch.ones(len(lengths), dtype=torch.long),
            torch.zeros(len(lengths), dtype=torch.long),
        ),
        text_hidden=hidden if include_hidden else None,
        multimodal_outputs={"codes": {"audio": codes, "ref": refs}},
        input_batch=batch,
        async_chunk=async_chunk,
    ).get_output()

    # Native publication recognizes the redundant full-payload channel by
    # identity, so a producer refactor must not introduce a shallow list copy.
    if async_chunk:
        assert output.pooler_output is None
    else:
        assert output.pooler_output is output.inter_stage_outputs
    for i, payload in enumerate(output.inter_stage_outputs):
        torch.testing.assert_close(payload["codes.audio"], codes[offsets[i] : offsets[i + 1]])
        torch.testing.assert_close(payload["codes.ref"], refs[i])
        if not async_chunk:
            assert output.pooler_output is not None
            if include_hidden:
                torch.testing.assert_close(payload["hidden"], hidden[offsets[i] : offsets[i + 1]])
            else:
                assert "hidden" not in payload


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.cpu
@pytest.mark.parametrize("declared_ids", [["req-b"], ["req-b", "req-a"]], ids=["absent", "explicit-none"])
def test_gepard_sparse_audio_routes_by_request_id_without_hidden_fallback(
    monkeypatch, mocker, async_chunk, declared_ids
) -> None:
    """A Gepard delta must not expose neighbour hidden state as audio."""
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_omni.outputs.mm_outputs import MultimodalPayload

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    audio = torch.arange(10 * 1024, dtype=torch.float32)
    sample_rate = torch.tensor(22050, dtype=torch.int32)
    batch = mocker.Mock(spec=InputBatch)
    batch.query_start_loc_np = np.array([0, 1, 2])
    batch.num_scheduled_tokens = np.array([1, 1])
    batch.num_reqs = 2
    batch.num_tokens_after_padding = 2
    batch.num_computed_tokens_np = np.zeros(2, dtype=np.int32)

    output = _async_output(
        req_ids=["req-a", "req-b"],
        sampler_output=SamplerOutput(
            torch.ones(2, 1, dtype=torch.long),
            None,
            None,
            torch.ones(2, dtype=torch.long),
            torch.zeros(2, dtype=torch.long),
        ),
        num_sampled_tokens=torch.ones(2, dtype=torch.long),
        text_hidden=hidden,
        multimodal_outputs={
            "model_outputs": [audio, None] if "req-a" in declared_ids else [audio],
            "sr": [sample_rate] * len(declared_ids),
            "meta": {"req_id": declared_ids, "sparse_audio": ["1"]},
        },
        input_batch=batch,
        async_chunk=async_chunk,
        engine_output_type="audio",
    ).get_output()

    payloads = output.multimodal_outputs if async_chunk else output.inter_stage_outputs
    assert payloads is not None
    # Gepard hidden rows are 1024 wide. Returning one without model_outputs
    # made the speech frontend encode it as a 1024-channel audio chunk.
    if "req-a" in declared_ids:
        # An aligned list may still have no waveform for an individual row.
        assert set(payloads[0]) == {"sr"}
        assert set(output.multimodal_outputs[0]) == {"sr"}
    else:
        assert payloads[0] in ({}, None)
    parsed = MultimodalPayload.from_raw(output.multimodal_outputs[1], "audio")
    assert parsed is not None
    torch.testing.assert_close(parsed.tensors["audio"], audio)
    if async_chunk:
        expected_keys = {"model_outputs", "sr"}
    else:
        expected_keys = {"hidden", "model_outputs", "sr"}
    assert payloads[1] is not None
    assert set(payloads[1]) == expected_keys
    if not async_chunk:
        torch.testing.assert_close(payloads[1]["hidden"], hidden[1:2])
    torch.testing.assert_close(payloads[1]["model_outputs"], audio)
    torch.testing.assert_close(payloads[1]["sr"], sample_rate)
    assert not any(key.startswith("meta.") for payload in payloads if payload for key in payload)


@pytest.mark.cpu
def test_non_audio_pooler_ignores_invalid_sparse_audio_declaration() -> None:
    """Non-audio stages keep dense routing even if audio metadata is malformed."""
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    codes = torch.arange(32, dtype=torch.long).reshape(2, 16)

    payloads = OmniARModelRunner._build_pooler_output_from_cpu(
        hidden,
        {
            "codes": {"audio": codes},
            "meta": {"req_id": ["req-b"], "sparse_audio": 1},
        },
        np.array([0, 1, 2]),
        np.array([1, 1]),
        2,
        req_ids=["req-a", "req-b"],
        engine_output_type="latent",
    )

    assert len(payloads) == 2
    for i, payload in enumerate(payloads):
        assert set(payload) == {"hidden", "codes.audio"}
        torch.testing.assert_close(payload["hidden"], hidden[i : i + 1])
        torch.testing.assert_close(payload["codes.audio"], codes[i : i + 1])


@pytest.mark.cpu
def test_pooler_misaligned_per_request_list_drops_key_not_request_zero(caplog) -> None:
    """A misaligned multi-element list must omit that field for the whole step."""
    hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    tts_bos = torch.full((1, 1, 2), 3.0)
    mm = {
        "codes": {"audio": [torch.zeros(2), torch.ones(2)]},
        "embed": {"tts_bos": [tts_bos]},
        "sr": 24000,
    }

    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        payloads = OmniARModelRunner._build_pooler_output_from_cpu(
            hidden,
            mm,
            np.array([0, 1, 2, 3]),
            np.array([1, 1, 1]),
            3,
            req_ids=["r0", "r1", "r2"],
            engine_output_type="latent",
        )

    for payload in payloads:
        assert "codes.audio" not in payload
        assert payload["sr"] == 24000
        torch.testing.assert_close(payload["embed.tts_bos"], tts_bos)
    matching = [record for record in caplog.records if "codes.audio" in record.getMessage()]
    assert len(matching) == 1


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.cpu
def test_pooler_singleton_request_list_does_not_broadcast_unregistered_key(async_chunk, caplog) -> None:
    """Dense-path singleton broadcast is restricted to SHARED_SINGLETON_PAYLOAD_KEYS."""
    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    tts_bos = torch.full((1, 1, 2), 3.0)
    tts_eos = torch.full((1, 1, 2), 4.0)
    tts_pad = torch.full((1, 1, 2), 5.0)
    r1_audio = torch.full((2,), 7.0)
    mm = {
        "codes": {"audio": [r1_audio]},
        "embed": {"tts_bos": [tts_bos], "tts_eos": [tts_eos], "tts_pad": [tts_pad]},
    }
    q_loc = np.array([0, 1, 2])
    counts = np.array([1, 1])

    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        if async_chunk:
            payloads, _ = OmniARModelRunner._build_async_chunk_outputs_from_mm(
                mm,
                q_loc,
                counts,
                2,
                2,
                req_ids=["r0", "r1"],
                engine_output_type="latent",
            )
            assert payloads is not None
        else:
            payloads = OmniARModelRunner._build_pooler_output_from_cpu(
                hidden,
                mm,
                q_loc,
                counts,
                2,
                req_ids=["r0", "r1"],
                engine_output_type="latent",
            )

    for payload in payloads:
        assert payload is not None
        assert "codes.audio" not in payload
        torch.testing.assert_close(payload["embed.tts_bos"], tts_bos)
        torch.testing.assert_close(payload["embed.tts_eos"], tts_eos)
        torch.testing.assert_close(payload["embed.tts_pad"], tts_pad)
    matching = [record for record in caplog.records if "codes.audio" in record.getMessage()]
    assert len(matching) == 1


@pytest.mark.cpu
def test_pooler_shared_singleton_keys_own_distinct_tensors_under_owned_snapshot() -> None:
    """owned_snapshot isolates singleton and repeated-list tensors without copying disjoint slices."""
    tts_bos = torch.full((1, 1, 2), 3.0)
    tts_eos = torch.full((1, 1, 2), 4.0)
    tts_pad = torch.full((1, 1, 2), 5.0)
    shared_sr = torch.tensor(24000, dtype=torch.int32)
    packed = torch.arange(6, dtype=torch.float32)
    disjoint_codes = [packed[:2], packed[2:]]
    mm = {
        "embed": {"tts_bos": [tts_bos], "tts_eos": [tts_eos], "tts_pad": [tts_pad]},
        "sr": [shared_sr, shared_sr],
        "codes": disjoint_codes,
    }

    payloads = OmniARModelRunner._build_pooler_output_from_cpu(
        None,
        mm,
        np.array([0, 1, 2]),
        np.array([1, 1]),
        2,
        req_ids=["r0", "r1"],
        engine_output_type="latent",
        owned_snapshot=True,
    )

    assert len(payloads) == 2
    for key, original in (
        ("embed.tts_bos", tts_bos),
        ("embed.tts_eos", tts_eos),
        ("embed.tts_pad", tts_pad),
        ("sr", shared_sr),
    ):
        expected = original.clone()
        torch.testing.assert_close(payloads[0][key], expected)
        torch.testing.assert_close(payloads[1][key], expected)
        assert payloads[0][key].data_ptr() != payloads[1][key].data_ptr()
        payloads[0][key].fill_(99)
        torch.testing.assert_close(payloads[1][key], expected)
    assert payloads[0]["codes"] is disjoint_codes[0]
    assert payloads[1]["codes"] is disjoint_codes[1]


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize(
    "bad_outputs",
    [
        pytest.param([torch.full((4,), 2.0)], id="short-missing-first"),
        pytest.param([], id="empty"),
        pytest.param([torch.full((4,), 1.0), torch.full((4,), 2.0), torch.full((4,), 3.0)], id="too-long"),
    ],
)
@pytest.mark.cpu
def test_sparse_audio_uses_sparse_index_and_omits_misaligned_field_for_whole_step(
    async_chunk, bad_outputs, caplog
) -> None:
    """Sparse routing slices aligned lists and omits mismatched fields for the whole step."""
    audio_r1 = torch.full((4,), 1.0)
    audio_r2 = torch.full((4,), 2.0)
    sr = torch.tensor(22050, dtype=torch.int32)
    mm_aligned = {
        "model_outputs": [audio_r1, audio_r2],
        "sr": [sr, sr],
        "meta": {"req_id": ["r1", "r2"], "sparse_audio": ["1"]},
    }
    q_loc = np.array([0, 1, 2, 3])
    counts = np.array([1, 1, 1])

    if async_chunk:
        _, payloads = OmniARModelRunner._build_async_chunk_outputs_from_mm(
            mm_aligned,
            q_loc,
            counts,
            3,
            3,
            req_ids=["r0", "r1", "r2"],
            engine_output_type="audio",
        )
        assert payloads is not None
        assert payloads[0] is None
    else:
        payloads = OmniARModelRunner._build_pooler_output_from_cpu(
            None,
            mm_aligned,
            q_loc,
            counts,
            3,
            req_ids=["r0", "r1", "r2"],
            engine_output_type="audio",
        )
        assert payloads[0] == {}

    assert payloads[1] is not None and payloads[2] is not None
    torch.testing.assert_close(payloads[1]["model_outputs"], audio_r1)
    torch.testing.assert_close(payloads[2]["model_outputs"], audio_r2)

    # A sparse field whose length disagrees with meta.req_id must be omitted for
    # EVERY request in the step (never routing a remaining row to index 0), while
    # preserving independently valid shared metadata such as scalar sr.
    mm_misaligned = {
        "model_outputs": bad_outputs,
        "sr": sr,
        "meta": {"req_id": ["r1", "r2"], "sparse_audio": ["1"]},
    }
    caplog.clear()
    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        if async_chunk:
            _, bad_payloads = OmniARModelRunner._build_async_chunk_outputs_from_mm(
                mm_misaligned,
                q_loc,
                counts,
                3,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert bad_payloads is not None
            assert bad_payloads[0] is None
        else:
            bad_payloads = OmniARModelRunner._build_pooler_output_from_cpu(
                None,
                mm_misaligned,
                q_loc,
                counts,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert bad_payloads[0] == {}

    for idx in (1, 2):
        assert bad_payloads[idx] is not None
        assert "model_outputs" not in bad_payloads[idx]
        torch.testing.assert_close(bad_payloads[idx]["sr"], sr)
    matching = [record for record in caplog.records if "model_outputs" in record.getMessage()]
    assert len(matching) == 1


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.cpu
def test_sparse_audio_mismatch_preserves_aligned_siblings_and_skips_invalid_declaration(
    monkeypatch, async_chunk, caplog
) -> None:
    """Valid sparse sibling lists survive a mismatched field; invalid markers log no list error."""
    from vllm_omni.worker import sparse_audio

    audio_r1 = torch.full((4,), 1.0)
    audio_r2 = torch.full((4,), 2.0)
    sr = torch.tensor(22050, dtype=torch.int32)
    q_loc = np.array([0, 1, 2, 3])
    counts = np.array([1, 1, 1])

    mm_partial = {
        "model_outputs": [audio_r1, audio_r2],
        "sr": [sr, sr],
        "meta": {"req_id": ["r1", "r2"], "sparse_audio": ["1"], "truncated": [0]},
    }
    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        if async_chunk:
            inter, client = OmniARModelRunner._build_async_chunk_outputs_from_mm(
                mm_partial,
                q_loc,
                counts,
                3,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert inter is None
            assert client is not None and client[0] is None
            payloads = client
        else:
            payloads = OmniARModelRunner._build_pooler_output_from_cpu(
                None,
                mm_partial,
                q_loc,
                counts,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert payloads[0] == {}

    assert payloads[1] is not None and payloads[2] is not None
    torch.testing.assert_close(payloads[1]["model_outputs"], audio_r1)
    torch.testing.assert_close(payloads[2]["model_outputs"], audio_r2)
    torch.testing.assert_close(payloads[1]["sr"], sr)
    torch.testing.assert_close(payloads[2]["sr"], sr)
    assert "meta.truncated" not in payloads[1] and "meta.truncated" not in payloads[2]
    assert len([r for r in caplog.records if "meta.truncated" in r.getMessage()]) == 1

    # Row count must match the declared meta.req_id count even when only one
    # declared ID is in the current batch.
    mm_declared_count = {
        "model_outputs": [audio_r2],
        "sr": sr,
        "meta": {"req_id": ["r1", "r_other"], "sparse_audio": ["1"]},
    }
    caplog.clear()
    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        if async_chunk:
            _, declared_payloads = OmniARModelRunner._build_async_chunk_outputs_from_mm(
                mm_declared_count,
                q_loc,
                counts,
                3,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert declared_payloads is not None
            assert declared_payloads[0] is None and declared_payloads[2] is None
        else:
            declared_payloads = OmniARModelRunner._build_pooler_output_from_cpu(
                None,
                mm_declared_count,
                q_loc,
                counts,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert declared_payloads[0] == {} and declared_payloads[2] == {}
    assert declared_payloads[1] is not None
    assert "model_outputs" not in declared_payloads[1]
    torch.testing.assert_close(declared_payloads[1]["sr"], sr)
    assert len([r for r in caplog.records if "model_outputs" in r.getMessage()]) == 1

    # Invalid sparse marker fails closed at routing without spurious list-length errors.
    monkeypatch.setattr(sparse_audio, "_logged_offenders", set())
    monkeypatch.setattr(sparse_audio, "_fail_closed_last_log_at", None)
    monkeypatch.setattr(sparse_audio, "_fail_closed_suppressed", 0)
    mm_invalid = {
        "model_outputs": [audio_r1],
        "sr": sr,
        "meta": {"req_id": ["r1"], "sparse_audio": torch.tensor([1, 1])},
    }
    caplog.clear()
    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        if async_chunk:
            inter_bad, client_bad = OmniARModelRunner._build_async_chunk_outputs_from_mm(
                mm_invalid,
                q_loc,
                counts,
                3,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert inter_bad is None and client_bad is None
        else:
            bad_rows = OmniARModelRunner._build_pooler_output_from_cpu(
                None,
                mm_invalid,
                q_loc,
                counts,
                3,
                req_ids=["r0", "r1", "r2"],
                engine_output_type="audio",
            )
            assert bad_rows == [{}, {}, {}]
    assert not [record for record in caplog.records if record.name == "vllm_omni.worker.omni_ar_model_runner"]


@pytest.mark.parametrize(
    "bad_outputs",
    [
        pytest.param([torch.full((4,), 2.0)], id="short"),
        pytest.param([], id="empty"),
        pytest.param([torch.full((4,), 1.0), torch.full((4,), 2.0), torch.full((4,), 3.0)], id="too-long"),
    ],
)
@pytest.mark.cpu
def test_sparse_audio_mismatch_omits_hidden_fallback_on_full_payload_path(bad_outputs, caplog) -> None:
    """Omitting misaligned sparse audio must also drop hidden so it is never remapped to audio."""
    from vllm_omni.outputs.mm_outputs import MultimodalPayload

    hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sr = torch.tensor(22050, dtype=torch.int32)
    mm_misaligned = {
        "model_outputs": bad_outputs,
        "sr": sr,
        "meta": {"req_id": ["r1", "r2"], "sparse_audio": ["1"]},
    }
    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        payloads = OmniARModelRunner._build_pooler_output_from_cpu(
            hidden,
            mm_misaligned,
            np.array([0, 1, 2, 3]),
            np.array([1, 1, 1]),
            3,
            req_ids=["r0", "r1", "r2"],
            engine_output_type="audio",
        )

    assert payloads[0] == {}
    for idx in (1, 2):
        payload = payloads[idx]
        assert "model_outputs" not in payload
        assert "hidden" not in payload
        torch.testing.assert_close(payload["sr"], sr)
        parsed = MultimodalPayload.from_raw(payload, "audio")
        assert parsed is not None
        assert "audio" not in parsed.tensors
        torch.testing.assert_close(parsed.tensors["sr"], sr)
    assert len([record for record in caplog.records if "model_outputs" in record.getMessage()]) == 1


@pytest.mark.cpu
def test_dense_audio_missing_or_misaligned_waveform_omits_hidden_fallback(caplog) -> None:
    """Dense audio stages drop hidden unless a supported waveform key carries a tensor."""
    from vllm_omni.outputs.mm_outputs import MultimodalPayload

    hidden = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    wav0 = torch.full((4,), 1.5)
    sr = torch.tensor(24000, dtype=torch.int32)
    q_loc = np.array([0, 1, 2])
    counts = np.array([1, 1])

    # Case 1: misaligned dense model_outputs and audio lists drop the field and suppress hidden fallback.
    for waveform_key in ("model_outputs", "audio"):
        caplog.clear()
        with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
            misaligned = OmniARModelRunner._build_pooler_output_from_cpu(
                hidden,
                {waveform_key: [wav0], "sr": sr},
                q_loc,
                counts,
                2,
                req_ids=["r0", "r1"],
                engine_output_type="audio",
            )
        for payload in misaligned:
            assert waveform_key not in payload
            assert "hidden" not in payload
            torch.testing.assert_close(payload["sr"], sr)
            parsed = MultimodalPayload.from_raw(payload, "audio")
            assert parsed is not None and "audio" not in parsed.tensors
        assert len([record for record in caplog.records if waveform_key in record.getMessage()]) == 1

    # Case 2: aligned dense list with explicit None drops hidden only for the silent request,
    # even when independent tensor metadata uses an audio.* key such as audio.sr.
    for waveform_key in ("model_outputs", "audio"):
        explicit_none = OmniARModelRunner._build_pooler_output_from_cpu(
            hidden,
            {waveform_key: [wav0, None], "sr": [sr, sr], "audio.sr": [sr, sr]},
            q_loc,
            counts,
            2,
            req_ids=["r0", "r1"],
            engine_output_type="audio",
        )
        torch.testing.assert_close(explicit_none[0][waveform_key], wav0)
        assert "hidden" in explicit_none[0]
        parsed_active = MultimodalPayload.from_raw(explicit_none[0], "audio")
        assert parsed_active is not None
        torch.testing.assert_close(parsed_active.tensors["audio"], wav0)
        torch.testing.assert_close(parsed_active.tensors["audio.sr"], sr)

        assert waveform_key not in explicit_none[1]
        assert "hidden" not in explicit_none[1]
        torch.testing.assert_close(explicit_none[1]["sr"], sr)
        torch.testing.assert_close(explicit_none[1]["audio.sr"], sr)
        parsed_silent = MultimodalPayload.from_raw(explicit_none[1], "audio")
        assert parsed_silent is not None and "audio" not in parsed_silent.tensors
        torch.testing.assert_close(parsed_silent.tensors["audio.sr"], sr)

    # Case 3: non-tensor values under "audio" (such as a nested dict containing tensor metadata)
    # cannot shadow hidden on the wire, so hidden is suppressed to prevent hidden-to-audio remapping.
    nested_audio = OmniARModelRunner._build_pooler_output_from_cpu(
        hidden,
        {"audio": {"waveform": [wav0, None], "sr": [sr, sr]}, "sr": [sr, sr]},
        q_loc,
        counts,
        2,
        req_ids=["r0", "r1"],
        engine_output_type="audio",
    )
    for payload in nested_audio:
        assert "hidden" not in payload
        torch.testing.assert_close(payload["sr"], sr)
        wire_payload = omni_ar_model_runner._ensure_tensor_values(payload)
        parsed_wire = MultimodalPayload.from_raw(wire_payload, "audio")
        assert parsed_wire is not None and "audio" not in parsed_wire.tensors
        torch.testing.assert_close(parsed_wire.tensors["sr"], sr)

    # Case 4: sparse audio with explicit None and tensor-valued audio.sr also drops hidden fallback.
    sparse_none = OmniARModelRunner._build_pooler_output_from_cpu(
        hidden,
        {
            "model_outputs": [wav0, None],
            "audio.sr": [sr, sr],
            "meta": {"req_id": ["r1", "r0"], "sparse_audio": ["1"]},
        },
        q_loc,
        counts,
        2,
        req_ids=["r0", "r1"],
        engine_output_type="audio",
    )
    assert "model_outputs" not in sparse_none[0]
    assert "hidden" not in sparse_none[0]
    torch.testing.assert_close(sparse_none[0]["audio.sr"], sr)
    parsed_sparse_silent = MultimodalPayload.from_raw(sparse_none[0], "audio")
    assert parsed_sparse_silent is not None and "audio" not in parsed_sparse_silent.tensors
    torch.testing.assert_close(parsed_sparse_silent.tensors["audio.sr"], sr)
    parsed_sparse_active = MultimodalPayload.from_raw(sparse_none[1], "audio")
    assert parsed_sparse_active is not None
    torch.testing.assert_close(parsed_sparse_active.tensors["audio"], wav0)
    torch.testing.assert_close(parsed_sparse_active.tensors["audio.sr"], sr)


@pytest.mark.cpu
def test_speculative_payload_with_trailing_non_speculative_request_logs_no_alignment_error(caplog) -> None:
    """Internal speculative staging lists stay batch-sized when trailing requests are non-speculative."""
    from vllm_omni.model_executor.models.qwen3_omni.speculative_payload import (
        STAGING_KEY,
        apply_speculative_payload,
        finalize_speculative_payload,
        prepare_speculative_payload,
    )

    rows = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    staged = prepare_speculative_payload(
        multimodal_outputs={"hidden_states": {"layers": {0: rows, 24: rows + 100}}},
        req_ids=["spec", "ordinary"],
        speculative_request_ids={"spec"},
        invalid_req_indices=(),
        sampled_token_ids=torch.tensor([[11, 12, -1], [21, -1, -1]]),
        input_token_ids=torch.tensor([10, 11, 12, 20]),
        input_positions=torch.tensor([3, 4, 5, 6]),
        query_start_loc=[0, 3, 4],
        prompt_lens=[3, 3],
        vocab_size=100,
        consumed_input_span=True,
        embed_input_ids=lambda ids: ids.float().unsqueeze(1),
    )
    finalized = finalize_speculative_payload(staged)
    assert finalized is not None
    assert len(finalized[STAGING_KEY]) == 2
    assert finalized[STAGING_KEY][1] is None

    with caplog.at_level("ERROR", logger="vllm_omni.worker.omni_ar_model_runner"):
        inter, _ = OmniARModelRunner._build_async_chunk_outputs_from_mm(
            finalized,
            query_start_loc_np=np.array([0, 3, 4]),
            num_scheduled_tokens=np.array([3, 1]),
            num_reqs=2,
            total_tokens=4,
            req_ids=["spec", "ordinary"],
            engine_output_type="latent",
            finalize_pooler_payload=apply_speculative_payload,
        )

    assert inter is not None and inter[0] is not None and inter[1] is not None
    assert inter[0]["ids.output"] == [10, 11]
    assert inter[0]["hidden_states.layer_0"].flatten().tolist() == [0.0, 1.0]
    assert "hidden_states.layer_24" not in inter[0]
    assert inter[1]["hidden_states.layer_0"].flatten().tolist() == [3.0]
    assert inter[1]["hidden_states.layer_24"].flatten().tolist() == [103.0]
    assert STAGING_KEY not in inter[0] and STAGING_KEY not in inter[1]
    assert not [record for record in caplog.records if record.name == "vllm_omni.worker.omni_ar_model_runner"]


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.cpu
def test_async_output_drops_rejected_draft_rows(monkeypatch, mocker, async_chunk):
    """Only rows of accepted tokens reach the next stage after draft verification."""
    from vllm.v1.worker.gpu.input_batch import InputBatch

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    # Each request verified three drafts: [last sampled, d1, d2, d3].
    hidden = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    ids = torch.arange(8).reshape(8, 1)
    batch = mocker.Mock(spec=InputBatch)
    batch.query_start_loc_np = np.array([0, 4, 8])
    batch.num_scheduled_tokens = np.array([4, 4])
    batch.num_reqs = 2
    batch.num_tokens_after_padding = 8
    batch.num_computed_tokens_np = np.zeros(2, dtype=np.int32)
    output = _async_output(
        req_ids=["req-0", "req-1"],
        sampler_output=SamplerOutput(
            sampled_token_ids=torch.ones(2, 4, dtype=torch.long),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.tensor([3, 1]),
            num_rejected=torch.tensor([1, 3]),
        ),
        num_sampled_tokens=torch.tensor([3, 1]),
        num_rejected_tokens=torch.tensor([1, 3]),
        text_hidden=hidden,
        multimodal_outputs={"latent_input_ids": ids},
        input_batch=batch,
        async_chunk=async_chunk,
    ).get_output()

    payloads = output.inter_stage_outputs
    torch.testing.assert_close(payloads[0]["latent_input_ids"], ids[0:3])
    torch.testing.assert_close(payloads[1]["latent_input_ids"], ids[4:5])
    if not async_chunk:
        torch.testing.assert_close(payloads[0]["hidden"], hidden[0:3])
        torch.testing.assert_close(payloads[1]["hidden"], hidden[4:5])


@pytest.mark.cpu
def test_rejected_rows_trim_latent_and_ledger_together_and_spare_prefill(monkeypatch, mocker):
    """A prefill request next to a verifying one keeps all its rows; the ledger stays row-aligned."""
    from vllm.v1.worker.gpu.input_batch import InputBatch

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    # Request 0: 3 prefill rows. Request 1: last sampled token + 3 drafts, 2 rejected.
    hidden = torch.arange(7 * 4, dtype=torch.float32).reshape(7, 4)
    ids = torch.arange(100, 107).reshape(7, 1)
    positions = torch.tensor([0, 1, 2, 20, 21, 22, 23]).reshape(7, 1)
    batch = mocker.Mock(spec=InputBatch)
    batch.query_start_loc_np = np.array([0, 3, 7])
    batch.num_scheduled_tokens = np.array([3, 4])
    batch.num_reqs = 2
    batch.num_tokens_after_padding = 8
    batch.num_computed_tokens_np = np.zeros(2, dtype=np.int32)
    output = _async_output(
        req_ids=["prefill", "verify"],
        sampler_output=SamplerOutput(
            sampled_token_ids=torch.ones(2, 4, dtype=torch.long),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.tensor([1, 2]),
            num_rejected=torch.tensor([0, 2]),
        ),
        num_sampled_tokens=torch.tensor([1, 2]),
        num_rejected_tokens=torch.tensor([0, 2]),
        text_hidden=hidden,
        multimodal_outputs={"latent": hidden, "latent_input_ids": ids, "latent_positions": positions},
        input_batch=batch,
        async_chunk=False,
    ).get_output()

    prefill, verify = output.inter_stage_outputs
    for payload, rows in ((prefill, slice(0, 3)), (verify, slice(3, 5))):
        torch.testing.assert_close(payload["latent"], hidden[rows])
        torch.testing.assert_close(payload["latent_input_ids"], ids[rows])
        torch.testing.assert_close(payload["latent_positions"], positions[rows])


@pytest.mark.cpu
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_full_payload_token_ranges_after_draft_rejection(monkeypatch, async_scheduling):
    from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)

    class _Accumulator(OmniConnectorModelRunnerMixin):
        def __init__(self) -> None:
            self._pending_full_payload_send: dict[str, Any] = {}
            self._custom_process_func = None

    acc = _Accumulator()
    steps = [
        (0, 0, 10, 0, list(range(0, 10))),
        (10, 10, 4, 2, [10, 11, 990, 991]),
        (14, 12, 4, 0, [12, 13, 14, 15]),
        (16, 16, 4, 2, [16, 17, 992, 993]),
    ]
    for cpu_upper_bound, computed, sched, rejected, row_vals in steps:
        hidden = torch.tensor(row_vals, dtype=torch.float32).reshape(sched, 1)
        cpu_computed = cpu_upper_bound if async_scheduling else computed
        batch = SimpleNamespace(
            query_start_loc_np=np.array([0, sched]),
            num_scheduled_tokens=np.array([sched]),
            num_computed_tokens_np=np.array([cpu_computed], dtype=np.int32),
            num_reqs=1,
            num_tokens_after_padding=sched,
        )
        out = _async_output(
            req_ids=["r0"],
            sampler_output=SamplerOutput(
                sampled_token_ids=torch.ones(1, 4, dtype=torch.long),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=torch.tensor([sched - rejected]),
                num_rejected=torch.tensor([rejected]),
            ),
            num_sampled_tokens=torch.tensor([sched - rejected]),
            num_rejected_tokens=torch.tensor([rejected]),
            num_computed_tokens_gpu=torch.tensor([computed], dtype=torch.int32) if async_scheduling else None,
            text_hidden=hidden,
            input_batch=batch,
            async_chunk=False,
        ).get_output()
        acc.accumulate_full_payload_output(
            "r0",
            out.inter_stage_outputs[0],
            request=None,
            token_range=out.full_payload_token_ranges["r0"],
        )

    materialized, _ = acc._materialize_full_payload_entry(acc._pending_full_payload_send["r0"])
    assert materialized["hidden"].flatten().tolist() == list(range(18))


@pytest.mark.cpu
@pytest.mark.parametrize("num_spec_tokens_to_schedule", [3, 0])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_sample_tokens_snapshots_gpu_computed_tokens_before_postprocess(
    monkeypatch, async_scheduling, num_spec_tokens_to_schedule
) -> None:
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    input_batch = SimpleNamespace(
        req_ids=["a", "b"],
        num_reqs=2,
        seq_lens=torch.tensor([14, 22]),
        idx_mapping=torch.tensor([1, 0]),
        query_start_loc=torch.tensor([0, 4, 8]),
        query_start_loc_np=np.array([0, 4, 8]),
        num_scheduled_tokens=np.array([4, 4]),
        num_computed_tokens_np=np.array([99, 88], dtype=np.int32),
        num_tokens_after_padding=8,
    )
    hidden = torch.zeros(8, 2)
    runner.execute_model_state = SimpleNamespace(
        input_batch=input_batch,
        hidden_states=hidden,
        finished_req_ids=set(),
        ec_connector_output=None,
        attn_metadata="attn",
        slot_mappings_by_layer="slots",
        aux_hidden_states=None,
        dp_sync_state=None,
        num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
    )
    runner._kv_extracted_req_ids = runner._last_aux_output = runner._last_multimodal_outputs = None
    runner.is_last_pp_rank, runner.pp_handler, runner.check_ep_fault = True, None, False
    runner.aux_output_connector = None
    runner.model_config = SimpleNamespace(async_chunk=False, model_stage="thinker", engine_output_type="latent")
    runner.vllm_config = SimpleNamespace(
        model_config=runner.model_config,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        kv_transfer_config=None,
    )
    runner.model = SimpleNamespace(compute_logits=lambda h: h)
    runner.model_state = SimpleNamespace(
        postprocess_model_output=MagicMock(return_value=(hidden, None)),
        supports_mm_inputs=False,
    )
    computed_gpu = torch.tensor([12, 20], dtype=torch.int32)
    runner.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.zeros(2, 24)),
        num_computed_tokens=SimpleNamespace(gpu=computed_gpu),
        prompt_len=SimpleNamespace(np=np.array([10, 10]), gpu=torch.tensor([10, 10])),
        draft_tokens=torch.zeros(2, 3, dtype=torch.long),
        last_sampled_tokens="last",
        next_prefill_tokens="next",
    )
    runner.main_stream = runner.output_copy_stream = MagicMock()
    runner.eplb = runner._finalize_native_data_plane_output = runner._reserve_native_data_plane_outputs = MagicMock()
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            draft_temperature=SimpleNamespace(gpu="temp"), seeds=SimpleNamespace(gpu="seeds")
        )
    )
    num_sampled, num_rejected = torch.tensor([2, 4]), torch.tensor([2, 0])
    runner.sample = MagicMock(
        return_value=(SimpleNamespace(sampled_token_ids=torch.zeros(2, 4, dtype=torch.long)), num_sampled, num_rejected)
    )
    runner.prompt_logprobs_worker = SimpleNamespace(
        compute_prompt_logprobs=MagicMock(return_value={}),
        compute_prompt_token_id_logprobs=MagicMock(return_value={}),
    )

    def _mutate_computed(*_args) -> None:
        computed_gpu.fill_(999)

    runner.postprocess_sampled = MagicMock(side_effect=_mutate_computed)
    runner.kv_connector = SimpleNamespace(
        post_forward=MagicMock(return_value=None),
        requires_step_completion=False,
        add_kv_checksums=lambda output: output,
    )
    runner.num_speculative_steps = 3
    runner._draft_workspace_lane = 1
    runner.adaptive_verification = None
    runner.draft_tokens_handler = MagicMock()
    runner.speculator = MagicMock(spec=["propose", "supports_mm_inputs"])
    runner.speculator.supports_mm_inputs = False
    runner.speculator.propose.return_value = torch.zeros(2, 3, dtype=torch.long)

    captured: dict[str, torch.Tensor | None] = {}

    def _capture_async_output(**kwargs):
        captured["num_computed_tokens_gpu"] = kwargs["num_computed_tokens_gpu"]
        return SimpleNamespace(copy_event=MagicMock())

    monkeypatch.setattr(omni_ar_model_runner, "OmniAsyncOutput", _capture_async_output)

    runner.sample_tokens(None)

    assert runner.postprocess_sampled.called
    assert computed_gpu.tolist() == [999, 999]
    assert captured["num_computed_tokens_gpu"] is not None
    assert captured["num_computed_tokens_gpu"].tolist() == [20, 12]


@pytest.mark.cpu
def test_finalized_full_payload_latent_ledger_is_accumulated_once(monkeypatch):
    from tests.engine.test_output_processor_text_and_payload import (
        _Detokenizer,
        _make_processor,
        _rehydrated_output,
    )
    from vllm_omni.outputs.output_modality import OutputModality

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    ids = torch.tensor([[11], [12], [13]])
    positions = torch.arange(3).reshape(-1, 1)
    hidden = torch.ones(3, 4)
    batch = SimpleNamespace(
        query_start_loc_np=np.array([0, 3]),
        num_scheduled_tokens=np.array([3]),
        num_reqs=1,
        num_tokens_after_padding=3,
    )
    # The MiniCPM-o duplex Thinker sampler publishes through finalize_multimodal
    # instead of the full-payload fallback that mirrors rows into both channels.
    output = _async_output(
        req_ids=["r"],
        multimodal_outputs={"latent": hidden, "latent_input_ids": ids, "latent_positions": positions},
        input_batch=batch,
        async_chunk=False,
        finalize_multimodal=lambda payload, _num_sampled: payload,
    ).get_output()
    assert output.multimodal_outputs is None
    assert output.pooler_output is output.inter_stage_outputs
    engine_output = _rehydrated_output(pooling_output=output.pooler_output[0])
    if output.multimodal_outputs:
        engine_output.multimodal_output = output.multimodal_outputs[0]
    processor, _ = _make_processor(OutputModality.LATENT, _Detokenizer())
    processed = processor.process_outputs([engine_output])
    payload = processed.request_outputs[0].outputs[0].multimodal_output
    torch.testing.assert_close(payload["latent_input_ids"], ids)
    torch.testing.assert_close(payload["latent_positions"], positions)
    torch.testing.assert_close(payload["latent"], hidden)


@pytest.mark.cpu
def test_async_chunk_output_stages_mm_on_copy_stream_before_get_output(monkeypatch) -> None:
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    calls = []

    def copy_mm(mm_outputs, **ctx):
        calls.append(ctx)
        return {"codes": {"audio": mm_outputs["codes"]["audio"].clone()}}

    monkeypatch.setattr(omni_ar_model_runner, "_async_copy_mm", copy_mm)
    source_codes = torch.tensor([[7, 8]], dtype=torch.long)
    input_batch = SimpleNamespace(query_start_loc_np=np.array([0, 1]), num_scheduled_tokens=[1], num_reqs=1)
    output = _async_output(
        multimodal_outputs={"codes": {"audio": source_codes}},
        input_batch=input_batch,
        copy_stream=(copy_stream := _FakeStream()),
        async_chunk=True,
    )
    # Staged once on the copy stream during construction, with one resolved pin-memory context for all D2H helpers.
    [ctx] = calls
    assert ctx["copy_stream"] is copy_stream and ctx["pin_memory"] is not None
    assert output._mm_snapshot["codes"]["audio"].device.type == "cpu"
    source_codes.fill_(99)  # a later graph replay cannot leak into the snapshot
    assert torch.equal(output.get_output().inter_stage_outputs[0]["codes.audio"], torch.tensor([[7, 8]]))


@pytest.mark.parametrize("prefill_first", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.cpu
def test_request_reference_codes_preserve_local_axis(prefill_first, padded):
    lengths = np.array([255, 1] if prefill_first else [1, 255])
    offsets = np.array([0, lengths[0], 256])
    size = 512 if padded else 256
    ref = torch.arange(size * 16).reshape(size, 16)
    refs = [ref, torch.empty(0)] if prefill_first else [torch.empty(0), ref]
    codes = torch.arange(size * 16).reshape(size, 16)
    outputs, _ = OmniARModelRunner._build_async_chunk_outputs_from_mm(
        {"codes": {"audio": codes, "ref": refs}}, offsets, lengths, 2, 256, size
    )
    index = 0 if prefill_first else 1
    assert torch.equal(outputs[index]["codes.ref"], ref)
    assert outputs[index]["codes.ref"].data_ptr() != ref.data_ptr()
    for i in range(2):
        assert torch.equal(outputs[i]["codes.audio"], codes[offsets[i] : offsets[i + 1]])


@pytest.mark.cpu
def test_stream_audio_cancel_rejects_inflight_output_and_id_reuse() -> None:
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer

    buffer = StreamingAudioBuffer(samples_per_frame=4, chunk_frames=3)
    cancelled = buffer.add("request")
    buffer.finish({"request"})
    replacement = buffer.add("request")
    assert cancelled.push(torch.ones(4), False) is None
    assert not cancelled.pending
    assert replacement.push(torch.full((4,), 2.0), False).tolist() == [2.0] * 4
    buffer.finish({"request"})
    assert not buffer.requests


@pytest.mark.cpu
def test_stream_audio_length_end_flushes_first_and_partial_chunks() -> None:
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer, StreamingAudioOutput

    buffer = StreamingAudioBuffer(samples_per_frame=4, chunk_frames=3)
    state = buffer.add("request")
    output = StreamingAudioOutput(
        torch.ones(1, 4),
        torch.tensor([True]),
        torch.tensor(24000),
        None,
        np.array([0, 1]),
        [state],
        np.array([True]),
    )
    assert output.get_output()[0]["model_outputs"].numel() == 4
    assert not state.active
    state = buffer.add("another")
    assert state.push(torch.ones(4), False).numel() == 4
    assert state.push(torch.ones(4), False) is None
    assert state.push(torch.ones(4), True).numel() == 8


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.cpu
def test_stream_audio_batch_views_retain_pcm_after_output_release(dtype):
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer, StreamingAudioOutput

    buffer = StreamingAudioBuffer(samples_per_frame=4, chunk_frames=3)
    states = [buffer.add("a"), buffer.add("b")]
    expected: list[list[torch.Tensor]] = [[], []]
    emitted: list[list[torch.Tensor]] = [[], []]
    for step in range(5):
        # Mixed prefill/decode spans, invalid rows, and a final partial chunk.
        wav = (torch.arange(16).reshape(4, 4) + 100 * step).to(dtype)
        valid = torch.tensor([False, True, True, step != 4])
        output = StreamingAudioOutput(
            wav,
            valid,
            torch.tensor(24000),
            None,
            np.array([0, 3, 4]),
            states,
            np.array([step == 4, step == 4]),
        )
        for i, (start, end) in enumerate([(0, 3), (3, 4)]):
            expected[i].append(wav[start:end][valid[start:end]].reshape(-1).clone())
        for i, payload in enumerate(output.get_output()):
            if payload is not None:
                emitted[i].append(payload["model_outputs"])
        del output, wav  # Pending views must keep the old host allocation alive.
    for i in range(2):
        assert torch.equal(torch.cat(emitted[i]), torch.cat(expected[i]))
        assert torch.cat(emitted[i]).dtype == dtype
        assert not states[i].active and not states[i].pending
        assert states[i].pending_samples == 0


@pytest.mark.cpu
def test_stream_audio_numpy_direct_first_cancel_and_mixed_fallback():
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer

    buffer = StreamingAudioBuffer(samples_per_frame=4, chunk_frames=3)
    state = buffer.add("r")
    state.accept_first_audio()
    assert state.push(np.arange(8, dtype=np.float32), False) is None
    assert state.pending_samples == 4
    # A dtype fallback can arrive while a NumPy frame is pending.
    chunk = state.push(torch.arange(8, 12, dtype=torch.bfloat16), True)
    assert chunk.tolist() == list(range(4, 12))
    assert state.pending_samples == 0
    buffer.finish({"r"})
    replacement = buffer.add("r")
    assert state.push(np.ones(4, dtype=np.float32), False) is None
    assert replacement.push(np.full(4, 99, dtype=np.float32), False).tolist() == [99] * 4
    replacement.push(np.ones(4, dtype=np.float32), False)
    assert replacement.pending_samples == 4
    buffer.finish({"r"})
    assert replacement.pending_samples == 0 and not replacement.pending


@pytest.mark.cpu
def test_stream_audio_prefill_length_end_reaches_output(mocker) -> None:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_omni.worker.model_states.mtp_model_state import MTPState
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer

    owner = mocker.Mock()
    owner.vllm_config.model_config.max_model_len = 4096
    owner._embed_dim = 0
    owner.device = torch.device("cpu")
    owner.model.has_talker_mtp = False
    eager = MTPState(owner)
    eager.decode_event = None
    eager._audio_buffer = StreamingAudioBuffer(4, 25)
    eager._audio_buffer.add("request")
    eager._frame_requests = {"request"}
    batch = InputBatch.__new__(InputBatch)
    batch.num_reqs, batch.req_ids = 1, ["request"]
    batch.num_computed_tokens_np = np.array([0])
    batch.num_scheduled_tokens = np.array([3])
    batch.idx_mapping_np = np.array([0])
    batch.query_start_loc_np = np.array([0, 3])
    batch.is_prefilling_np = np.array([True])
    states = RequestState.__new__(RequestState)
    states.max_seq_len = np.array([4])
    mm = {
        "model_outputs": torch.ones(3, 4),
        "meta": {"codec_frame_valid": torch.tensor([0, 0, 1])},
        "sr": [torch.tensor(24000)],
    }
    output = eager.prepare_audio_output(batch, states, mm)
    assert output.get_output()[0]["model_outputs"].numel() == 4
    assert "model_outputs" not in mm


@pytest.mark.cpu
def test_stream_audio_preemption_preserves_position_rng_and_pending_pcm(mocker) -> None:
    from vllm_omni.worker.model_states.mtp_model_state import MTPState, TalkerInputs
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer

    owner = mocker.Mock()
    owner.intermediate_buffer.buffers = [{} for _ in range(6)]
    generator = torch.Generator().manual_seed(42)
    saved = [torch.arange(6)]
    owner.model.stream_decoder.save_slot.return_value = saved
    owner._embed_dim = 0
    owner.device = torch.device("cpu")
    owner.model.has_talker_mtp = False
    eager = MTPState(owner)
    owner._mtp_state = eager
    eager._mtp_generators = {"request": generator}
    eager.stream_pos = {"request": 37}
    eager.embeds = torch.arange(18).reshape(6, 3).float()
    eager.ready = {}
    eager._talker_inputs["request"] = TalkerInputs(torch.ones(20, 3), 10)
    eager._side_stream = mocker.Mock()
    eager._audio_buffer = StreamingAudioBuffer(4, 25)
    request = eager._audio_buffer.add("request")
    request.push(torch.ones(4), False)
    request.push(torch.ones(4), False)
    eager.suspend_audio("request", 2)
    eager.stream_pos.clear()
    owner._mtp_state._mtp_generators.clear()
    eager.resume_audio("request", 5)
    assert eager.stream_pos["request"] == 37
    assert owner._mtp_state._mtp_generators["request"] is generator
    assert eager._restore_audio["request"] is saved
    assert sum(part.numel() for part in request.pending) == 4
    # A second preemption can happen before the restored slot is used.
    eager.suspend_audio("request", 5)
    owner.model.stream_decoder.save_slot.assert_called_once_with(2)
    eager.finish_audio({"request"})
    assert not eager._suspended_audio and not eager._restore_audio
    assert not eager._audio_buffer.requests and not request.active


@pytest.mark.cpu
def test_stream_audio_replay_uses_exact_inputs_and_consumes_last_frame_once(mocker):
    from vllm_omni.worker.model_states.mtp_model_state import MTPState, TalkerInputs

    owner = mocker.Mock()
    owner.model.preprocess.return_value = (None, None, {"mtp_inputs": (None, torch.tensor([[2.0, 3.0]]))})
    owner.intermediate_buffer.buffers = [{"req_id": "request"}]
    owner._embed_dim = 0
    owner.device = torch.device("cpu")
    owner.model.has_talker_mtp = False
    eager = MTPState(owner)
    eager.embeds = torch.tensor([[20.0, 30.0]])
    eager._restore_audio["request"] = []
    history = torch.arange(8).reshape(4, 2).float()
    eager._talker_inputs["request"] = TalkerInputs(history, 4)
    first = torch.empty(2, 2)
    assert eager.replay_inputs("request", 0, 0, torch.ones(2), first)
    torch.testing.assert_close(first, history[:2])
    owner.model.preprocess.assert_not_called()
    last = torch.empty(3, 2)
    assert eager.replay_inputs("request", 0, 2, torch.ones(3), last)
    torch.testing.assert_close(last, torch.cat((history[2:], torch.tensor([[22.0, 33.0]]))))
    owner.model.preprocess.assert_called_once()
    with pytest.raises(RuntimeError, match="exceeds saved inputs"):
        eager.replay_inputs("request", 0, 4, torch.ones(2), torch.empty(2, 2))


@pytest.mark.cpu
def test_stream_reference_priming_groups_lengths_without_padding_or_slot_aliasing(mocker):
    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration

    primes = [(4, torch.full((26, 2), 4)), (1, torch.full((3, 2), 1)), (7, torch.full((26, 2), 7))]
    calls = []

    def stream(codes, slots, pos):
        calls.append((codes.clone(), slots.clone(), pos.clone()))

    decoder = mocker.Mock(side_effect=stream, device=torch.device("cpu"))
    model = mocker.Mock(
        stream_decoder=decoder, stream_prime_graphs=None, stream_prime_pieces={}, stream_chunk_frames=25
    )
    Qwen3TTSTalkerForConditionalGeneration.prime_stream_decoder(model, primes)
    assert len(calls) == 3
    for (codes, slots, pos), frames, indices, position in zip(
        calls, [25, 1, 3], [[4, 7], [4, 7], [1]], [0, 25, 0], strict=True
    ):
        assert codes.shape == (len(indices), frames, 2)
        assert codes.dtype == slots.dtype == pos.dtype == torch.int32
        assert slots.tolist() == indices and pos.tolist() == [position] * len(indices)
        for row, idx in enumerate(indices):
            assert torch.all(codes[row] == idx)
    Qwen3TTSTalkerForConditionalGeneration.prime_stream_decoder(model, [])
    assert len(calls) == 3


@pytest.mark.parametrize("context_frames", [25, 72])
@pytest.mark.cpu
def test_model_owned_reference_context_respects_configured_boundary(mocker, context_frames):
    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration

    model = mocker.Mock(stream_ref_context_frames=context_frames, talker_config=mocker.Mock(num_code_groups=16))
    reference = torch.arange(100 * 16).reshape(100, 16)
    info = {"codes": {"ref": reference}}
    got = Qwen3TTSTalkerForConditionalGeneration.get_stream_ref_context(model, info)
    torch.testing.assert_close(got, reference[-context_frames:])
    assert info["codes"]["ref"] is reference
    assert Qwen3TTSTalkerForConditionalGeneration.get_stream_ref_context(model, {}) is None
    assert (
        Qwen3TTSTalkerForConditionalGeneration.get_stream_ref_context(model, {"codes": {"ref": torch.empty(0)}}) is None
    )


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.cpu
def test_model_owned_audio_finalizer_runs_after_copy_without_hidden(monkeypatch, streaming):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=np.array([0, 1, 4]),
        num_scheduled_tokens=np.array([1, 3]),
        num_tokens_after_padding=4,
    )
    snapshot = torch.tensor([[10, 11], [20, 21]])
    seen = []

    def finalize(payload, counts):
        seen.append(counts)
        return {"codes": {"audio": [payload["snapshot"][0:1].clone(), torch.empty(0, dtype=torch.long)]}}

    result = _async_output(
        req_ids=["audio", "partial"],
        sampler_output=SamplerOutput(
            torch.tensor([[99], [100]]), None, None, torch.tensor([1, 1]), torch.tensor([0, 0])
        ),
        num_sampled_tokens=torch.tensor([1, 0]),
        multimodal_outputs={"snapshot": snapshot},
        input_batch=batch,
        async_chunk=streaming,
        finalize_multimodal=finalize,
    ).get_output()
    snapshot.zero_()
    assert seen == [[1, 0]]
    assert result.sampled_token_ids == [[99], []]
    assert result.inter_stage_outputs[0]["codes.audio"].tolist() == [[10, 11]]
    assert result.inter_stage_outputs[1]["codes.audio"].numel() == 0
    assert (result.pooler_output is None) == streaming


@pytest.mark.cpu
def test_stream_audio_history_replays_exact_inputs_after_batch_reordering(mocker):
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_omni.worker.model_states.mtp_model_state import MTPState

    owner = mocker.Mock()
    owner.vllm_config.model_config.max_model_len = 12
    owner._embed_dim = 0
    owner.device = torch.device("cpu")
    owner.model.has_talker_mtp = False
    eager = MTPState(owner)
    eager.embeds = torch.zeros(2, 3)
    first = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    second = torch.arange(9, 18, dtype=torch.float32).reshape(3, 3)
    expected = {"a": torch.cat((first[:2], second[2:])), "b": torch.cat((first[2:], second[:2]))}
    batch = InputBatch.__new__(InputBatch)
    batch.num_reqs = 2
    batch.req_ids = ["a", "b"]
    batch.idx_mapping_np = np.array([0, 1])
    batch.query_start_loc_np = np.array([0, 2, 3])
    batch.num_computed_tokens_np = np.array([0, 0])
    eager.record_inputs(batch, first)
    batch.req_ids = ["b", "a"]
    batch.idx_mapping_np = np.array([1, 0])
    batch.num_computed_tokens_np = np.array([1, 2])
    eager.record_inputs(batch, second)
    # Later input-buffer reuse must not change the conditioned replay history.
    first.fill_(-1)
    second.fill_(-2)
    for request_id, wanted in expected.items():
        eager._restore_audio[request_id] = []
        replayed = torch.empty_like(wanted)
        assert eager.replay_inputs(request_id, 0, 0, torch.zeros(3, dtype=torch.long), replayed)
        torch.testing.assert_close(replayed, wanted)


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.cpu
def test_stream_audio_direct_first_requires_only_real_pcm_on_terminal(valid):
    from vllm_omni.data_entry_keys import FIRST_AUDIO_REQUIRED_KEY
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer, StreamingAudioOutput

    buffer = StreamingAudioBuffer(samples_per_frame=4, chunk_frames=3)
    state = buffer.add("r")
    state.accept_first_audio()
    first = StreamingAudioOutput(
        torch.arange(4).reshape(1, 4),
        torch.tensor([valid]),
        torch.tensor(24000),
        None,
        np.array([0, 1]),
        [state],
        np.array([True]),
    )
    payload = first.get_output()[0]
    if valid:
        assert payload == {FIRST_AUDIO_REQUIRED_KEY: torch.tensor(True)}
    else:
        assert payload is None  # EOS has no promised first PCM to wait for.
    assert not state.active and not state.pending
    buffer.finish({"r"})
    replacement = buffer.add("r")
    assert replacement.push(torch.full((4,), 99), False).tolist() == [99] * 4


@pytest.mark.cpu
def test_stream_audio_direct_first_drops_one_frame_and_retains_partial_suffix():
    from vllm_omni.worker.streaming_audio import AudioRequest

    state = AudioRequest(samples_per_frame=4, chunk_frames=3)
    state.accept_first_audio()
    assert state.push(torch.arange(4), False) is None
    assert state.first_audio_required and state.emitted
    assert state.push(torch.arange(4, 8), False) is None
    chunk = state.push(torch.arange(8, 12), True)
    assert chunk.tolist() == list(range(4, 12))
    assert not state.active and not state.pending


@pytest.mark.parametrize("consumer", ["pcm_only", "finalizer", "extra"])
@pytest.mark.cpu
def test_stream_audio_snapshot_skips_discarded_code_partition(monkeypatch, mocker, consumer):
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_omni.worker.output_snapshot import RequestOutputSnapshot
    from vllm_omni.worker.streaming_audio import StreamingAudioBuffer, StreamingAudioOutput

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    monkeypatch.setattr(
        OmniARModelRunner,
        "_build_async_chunk_outputs_from_mm",
        lambda *args: pytest.fail("in-stage PCM unnecessarily partitioned code outputs"),
    )
    batch = InputBatch.__new__(InputBatch)
    batch.num_reqs = 3
    batch.query_start_loc_np = np.array([0, 1, 2, 4])
    batch.num_scheduled_tokens = np.array([1, 1, 2])
    batch.num_tokens_after_padding = 4
    buffer = StreamingAudioBuffer(samples_per_frame=4, chunk_frames=3)
    states = [buffer.add(request_id) for request_id in ["frame", "eos", "prefill"]]
    wav = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    streaming_audio = StreamingAudioOutput(
        wav,
        torch.tensor([True, False, True, False]),
        torch.tensor(24000),
        None,
        batch.query_start_loc_np.copy(),
        states,
        np.array([False, False, True]),
    )
    copy_mm = mocker.spy(omni_ar_model_runner, "_async_copy_mm")

    def finalize(payload, counts):
        assert payload["codes"]["audio"].shape == (4, 2)
        return RequestOutputSnapshot([None] * batch.num_reqs)

    finalizer = mocker.Mock(side_effect=finalize) if consumer == "finalizer" else None
    extra = ({"extra": torch.tensor([7])}, _FakeEvent()) if consumer == "extra" else None
    result = _async_output(
        req_ids=["frame", "eos", "prefill"],
        sampler_output=SamplerOutput(torch.tensor([[1], [2], [3]]), None, None, None, None),
        num_sampled_tokens=torch.tensor([1, 1, 1]),
        multimodal_outputs={"codes": {"audio": torch.ones(4, 2)}},
        input_batch=batch,
        async_chunk=True,
        streaming_audio=streaming_audio,
        finalize_multimodal=finalizer,
        extra_multimodal_outputs=extra,
    ).get_output()
    assert copy_mm.call_count == {"pcm_only": 0, "finalizer": 1, "extra": 2}[consumer]
    if finalizer is not None:
        finalizer.assert_called_once()
    wav.fill_(-1)
    assert result.inter_stage_outputs is None
    assert result.multimodal_outputs[0]["model_outputs"].tolist() == [0, 1, 2, 3]
    assert result.multimodal_outputs[1] == {}
    assert result.multimodal_outputs[2]["model_outputs"].tolist() == [8, 9, 10, 11]
    assert not states[1].active and not states[2].active


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.cpu
def test_request_owned_snapshot_skips_generic_partition(monkeypatch, streaming):
    from vllm_omni.worker.output_snapshot import RequestOutputSnapshot

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    monkeypatch.setattr(
        OmniARModelRunner,
        "_build_async_chunk_outputs_from_mm",
        lambda *args: pytest.fail("already partitioned payload was repartitioned"),
    )
    batch = SimpleNamespace(
        num_reqs=2,
        query_start_loc_np=np.array([0, 1, 4]),
        num_scheduled_tokens=np.array([1, 3]),
        num_tokens_after_padding=4,
    )
    snapshot = torch.tensor([[10, 11], [20, 21]])

    def finalize(payload, counts):
        return RequestOutputSnapshot([{"codes.audio": payload["snapshot"][0:1].clone()}, None])

    result = _async_output(
        req_ids=["audio", "partial"],
        sampler_output=SamplerOutput(
            torch.tensor([[99], [100]]), None, None, torch.tensor([1, 1]), torch.tensor([0, 0])
        ),
        num_sampled_tokens=torch.tensor([1, 0]),
        multimodal_outputs={"snapshot": snapshot},
        input_batch=batch,
        async_chunk=streaming,
        finalize_multimodal=finalize,
    ).get_output()
    snapshot.zero_()
    assert result.inter_stage_outputs[0]["codes.audio"].tolist() == [[10, 11]]
    assert result.inter_stage_outputs[1] is None
    assert (result.pooler_output is None) == streaming
    if not streaming:
        assert result.pooler_output is result.inter_stage_outputs


@pytest.mark.cpu
def test_stage0_async_chunk_publishes_thinker_latent_once(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    batch = SimpleNamespace(
        num_reqs=1,
        query_start_loc_np=np.array([0, 2]),
        num_scheduled_tokens=np.array([2]),
        num_tokens_after_padding=2,
    )
    latent = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    # Stage 0 does not send connector chunks, so the orchestrator pooler keeps
    # the latent. The client channel must not mirror it.
    result = _async_output(
        sampler_output=SamplerOutput(torch.tensor([[7]]), None, None, torch.tensor([1]), torch.tensor([0])),
        num_sampled_tokens=torch.tensor([1]),
        multimodal_outputs={"latent": latent},
        input_batch=batch,
        async_chunk=True,
        partition_async_payload=False,
    ).get_output()
    assert result.multimodal_outputs is None
    assert result.pooler_output[0]["latent"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert result.inter_stage_outputs[0]["latent"].tolist() == [[1.0, 2.0], [3.0, 4.0]]

    partitioned = _async_output(
        sampler_output=SamplerOutput(torch.tensor([[7]]), None, None, torch.tensor([1]), torch.tensor([0])),
        num_sampled_tokens=torch.tensor([1]),
        multimodal_outputs={"latent": latent.clone()},
        input_batch=batch,
        async_chunk=True,
    ).get_output()
    assert partitioned.pooler_output is None
    assert partitioned.multimodal_outputs is None
    assert partitioned.inter_stage_outputs[0]["latent"].tolist() == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.cpu
def test_stream_history_allocates_only_for_scheduled_requests():
    from vllm_omni.worker.model_states.mtp_model_state import MTPState

    owner = SimpleNamespace(
        model=SimpleNamespace(stream_decoder=object()),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=64)),
    )
    batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["request"],
        idx_mapping_np=np.array([127]),
        num_computed_tokens_np=np.array([0]),
        query_start_loc_np=np.array([0, 1]),
    )
    owner._embed_dim = 0
    owner.device = torch.device("cpu")
    owner.model.has_talker_mtp = False
    state = MTPState(owner)
    embeds = torch.arange(4).reshape(1, 4).float()
    state.record_inputs(batch, embeds)
    history = state._talker_inputs["request"]
    assert history.embeds.untyped_storage().nbytes() == 64 * 4 * embeds.element_size()
    torch.testing.assert_close(history.embeds[:1], embeds)
    state.finish_audio({"request"})
    assert not state._talker_inputs


@pytest.mark.parametrize(
    "method, aux, async_chunk, payload_model, data_plane, session_mode, expected",
    [
        pytest.param("dflash", True, True, True, False, "turn", True, id="dflash"),
        pytest.param("dflash", True, True, True, True, "turn", True, id="dflash-native-turn"),
        pytest.param("dflash", True, True, True, True, "duplex", True, id="dflash-native-duplex"),
        pytest.param("dflash", False, True, True, False, "turn", False, id="dflash-without-shared-aux"),
        pytest.param("ngram_gpu", False, True, True, False, "turn", True, id="ngram_gpu"),
        pytest.param("ngram_gpu", False, True, True, True, "turn", True, id="ngram_gpu-native-turn"),
        pytest.param("ngram_gpu", False, True, True, True, "duplex", False, id="ngram_gpu-native-duplex"),
        pytest.param("ngram_gpu", False, False, True, False, "turn", False, id="ngram_gpu-without-async-chunk"),
        pytest.param("ngram_gpu", False, True, False, False, "turn", False, id="ngram_gpu-other-model"),
        pytest.param("ngram", False, True, True, False, "turn", False, id="ngram"),
        pytest.param("draft_model", False, True, True, False, "turn", False, id="draft_model"),
        pytest.param(None, False, True, True, False, "turn", False, id="no-speculation"),
        pytest.param(None, True, True, True, False, "turn", False, id="shared-aux-without-speculation"),
        pytest.param("dspark", True, True, True, False, "turn", False, id="dspark-with-shared-aux"),
    ],
)
@pytest.mark.cpu
def test_scheduler_speculative_payload_gate(
    method, aux, async_chunk, payload_model, data_plane, session_mode, expected
):
    runner = object.__new__(OmniARModelRunner)
    runner.speculative_config = None if method is None else SimpleNamespace(method=method)
    runner.use_aux_hidden_state_outputs = aux
    runner.model = SimpleNamespace(extract_aux_hidden_states=lambda output: None)
    if payload_model:
        runner.model.supports_speculative_payload = True
    runner._omni_data_plane = object() if data_plane else None
    runner.model_config = SimpleNamespace(
        async_chunk=async_chunk,
        supports_native_mrv2_data_plane=data_plane,
        supports_resumable_speech=True,
        session_mode=session_mode,
    )
    assert runner._uses_scheduler_speculative_payload() is expected
    if data_plane and expected:
        runner.model_config.supports_resumable_speech = False
        assert not runner._uses_scheduler_speculative_payload()


@pytest.mark.cpu
def test_native_resumable_requires_declared_speech_support():
    config = SimpleNamespace(
        async_chunk=True,
        supports_native_mrv2_data_plane=True,
        session_mode="turn",
        hf_config=SimpleNamespace(model_type="qwen3_omni_moe"),
    )
    assert not uses_native_resumable_speech(config)


@pytest.mark.cpu
def test_failed_deferred_draft_is_not_retried(monkeypatch):
    runner = object.__new__(OmniARModelRunner)
    args = tuple(object() for _ in range(5))
    runner._pending_duplex_draft = args

    def fail(*actual):
        assert actual == args
        assert runner._pending_duplex_draft is None
        assert torch.is_inference_mode_enabled()
        raise RuntimeError("failed proposal")

    runner._propose_draft_tokens = fail
    readback = MagicMock(return_value="tokens")
    monkeypatch.setattr(omni_ar_model_runner.OmniGPUModelRunner, "take_draft_token_ids", readback)
    with pytest.raises(RuntimeError, match="failed proposal"):
        runner.take_draft_token_ids()
    readback.assert_not_called()
    assert runner.take_draft_token_ids() == "tokens"


@pytest.mark.parametrize("meta_per_request", [False, True])
@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.cpu
def test_async_output_trims_request_scoped_lists_and_preserves_static_axes(
    monkeypatch, mocker, async_chunk, meta_per_request
) -> None:
    """Request-scoped token lists drop rejected draft rows without cropping reference or media axes."""
    from vllm.v1.worker.gpu.input_batch import InputBatch

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    hidden = torch.arange(8 * 3, dtype=torch.float32).reshape(8, 3)
    mel_r0 = torch.tensor([[10], [11], [91], [92]], dtype=torch.long)
    mel_r1 = torch.tensor([[20], [21], [22], [23]], dtype=torch.long)
    lat_r0 = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    lat_r1 = torch.arange(100, 112, dtype=torch.float32).reshape(4, 3)
    valid_r0 = torch.tensor([1, 1, 0, 1], dtype=torch.long)
    valid_r1 = torch.tensor([1, 1, 1, 1], dtype=torch.long)
    ref_codes = torch.arange(4 * 16, dtype=torch.long).reshape(4, 16)
    s_ref = torch.full((4, 3), 7.0)
    quad_audio = torch.linspace(0.0, 1.0, steps=32).reshape(4, 8)

    batch = mocker.Mock(spec=InputBatch)
    batch.query_start_loc_np = np.array([0, 4, 8])
    batch.num_scheduled_tokens = np.array([4, 4])
    batch.num_reqs = 2
    batch.num_tokens_after_padding = 8
    batch.num_computed_tokens_np = np.array([5, 10], dtype=np.int32)

    meta_payload: Any = (
        [
            {"codec_frame_valid": valid_r0, "S_ref": s_ref},
            {"codec_frame_valid": valid_r1, "S_ref": s_ref},
        ]
        if meta_per_request
        else {
            "codec_frame_valid": [valid_r0, valid_r1],
            "S_ref": [s_ref, s_ref],
        }
    )
    mm_outputs = {
        "codes": {"mel": [mel_r0, mel_r1], "audio": [mel_r0, mel_r1], "ref": [ref_codes, ref_codes]},
        "hidden_states": {"latent": [lat_r0, lat_r1], "layers": {"0": [[lat_r0], [lat_r1]]}},
        "meta": meta_payload,
        "model_outputs": [quad_audio, quad_audio],
    }
    output = _async_output(
        req_ids=["verify-reject", "verify-accept"],
        sampler_output=SamplerOutput(
            sampled_token_ids=torch.ones(2, 4, dtype=torch.long),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.tensor([2, 4]),
            num_rejected=torch.tensor([2, 0]),
        ),
        num_sampled_tokens=torch.tensor([2, 4]),
        num_rejected_tokens=torch.tensor([2, 0]),
        text_hidden=hidden,
        multimodal_outputs=mm_outputs,
        input_batch=batch,
        async_chunk=async_chunk,
        engine_output_type="latent",
    ).get_output()

    inter = output.inter_stage_outputs
    assert inter is not None and inter[0] is not None and inter[1] is not None
    torch.testing.assert_close(inter[0]["codes.audio"], mel_r0[:2])
    torch.testing.assert_close(inter[1]["codes.audio"], mel_r1)
    torch.testing.assert_close(inter[0]["codes.mel"], mel_r0[:2])
    torch.testing.assert_close(inter[1]["codes.mel"], mel_r1)
    torch.testing.assert_close(inter[0]["hidden_states.latent"], lat_r0[:2])
    torch.testing.assert_close(inter[1]["hidden_states.latent"], lat_r1)
    torch.testing.assert_close(inter[0]["hidden_states.layer_0"][0], lat_r0[:2])
    torch.testing.assert_close(inter[1]["hidden_states.layer_0"][0], lat_r1)
    torch.testing.assert_close(inter[0]["meta.codec_frame_valid"], valid_r0[:2])
    torch.testing.assert_close(inter[1]["meta.codec_frame_valid"], valid_r1)
    torch.testing.assert_close(inter[0]["codes.ref"], ref_codes)
    torch.testing.assert_close(inter[1]["codes.ref"], ref_codes)
    torch.testing.assert_close(inter[0]["meta.S_ref"], s_ref)
    torch.testing.assert_close(inter[1]["meta.S_ref"], s_ref)
    if async_chunk:
        assert output.multimodal_outputs is not None
        torch.testing.assert_close(output.multimodal_outputs[0]["model_outputs"], quad_audio)
        torch.testing.assert_close(output.multimodal_outputs[1]["model_outputs"], quad_audio)
    else:
        torch.testing.assert_close(inter[0]["model_outputs"], quad_audio)
        torch.testing.assert_close(inter[1]["model_outputs"], quad_audio)


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.cpu
def test_speculative_output_preserves_cumulative_audio_snapshot(monkeypatch, async_chunk):
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    from tests.model_executor.models.moss_tts.test_per_request_codes import _make_bare_delay_talker
    from vllm_omni.data_entry_keys import unflatten_payload
    from vllm_omni.model_executor.stage_input_processors.moss_tts import talker2codec_delay_async_chunk

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    talker = _make_bare_delay_talker()
    prior = torch.arange(3 * talker.n_vq).reshape(3, -1)
    info = {"audio_codes": {"accumulated": prior}}
    output = talker.make_omni_output(
        torch.arange(4.0).reshape(-1, 1), model_intermediate_buffer=[info], request_token_spans=[(0, 4)]
    )
    batch = InputBatch.make_dummy(1, 4, InputBuffers(1, 4, torch.device("cpu")))
    sampled = SamplerOutput(torch.ones(1, 4, dtype=torch.long), None, None, torch.tensor([2]), torch.tensor([2]))
    result = _async_output(
        multimodal_outputs=output.multimodal_outputs,
        sampler_output=sampled,
        num_sampled_tokens=sampled.num_sampled,
        num_rejected_tokens=sampled.num_rejected,
        input_batch=batch,
        async_chunk=async_chunk,
    ).get_output()

    manager = SimpleNamespace()
    request = SimpleNamespace(request_id="req-0")
    talker2codec_delay_async_chunk(manager, {"codes": {"audio": prior}}, request)
    talker2codec_delay_async_chunk(manager, unflatten_payload(result.inter_stage_outputs[0]), request)
    torch.testing.assert_close(manager._moss_tts_state["req-0"]["accumulated"], info["audio_codes"]["accumulated"])


def _mock_spec_input_batch(mocker, counts: list[int], computed_np: list[int]):
    from vllm.v1.worker.gpu.input_batch import InputBatch

    total = sum(counts)
    batch = mocker.Mock(spec=InputBatch)
    batch.query_start_loc_np = np.array([0, *np.cumsum(counts)])
    batch.num_scheduled_tokens = np.array(counts)
    batch.num_reqs = len(counts)
    batch.num_tokens_after_padding = total
    batch.num_computed_tokens_np = np.array(computed_np, dtype=np.int32)
    return batch


@pytest.mark.parametrize("finalize", [None, lambda payload, _counts: payload], ids=["direct", "finalized"])
@pytest.mark.cpu
def test_speculative_full_payload_token_ranges_use_pre_step_gpu_progress(monkeypatch, mocker, finalize) -> None:
    """Device-snapshotted num_computed_tokens prevents stale host counts from dropping accepted rows."""
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    acc = _OmniConnectorPayloadTransportMixin()
    acc._pending_full_payload_send = {}
    acc._custom_process_func = None
    req_state = object()
    computed_gpu = torch.tensor([99, 5], dtype=torch.int32)

    steps = (
        (4, 2, 2, [[10], [11], [90], [91]], 7, (5, 7)),
        (3, 2, 1, [[12], [13], [92]], 9, (7, 9)),
    )
    for sched, sampled_n, rejected_n, mel_rows, next_gpu, expected_range in steps:
        batch = _mock_spec_input_batch(mocker, [sched], [5])
        snap = computed_gpu.index_select(0, torch.tensor([1]))
        sampled = SamplerOutput(
            torch.ones(1, sched, dtype=torch.long),
            None,
            None,
            torch.tensor([sampled_n]),
            torch.tensor([rejected_n]),
        )
        pending = _async_output(
            req_ids=["spec-req"],
            sampler_output=sampled,
            num_sampled_tokens=sampled.num_sampled,
            num_rejected_tokens=sampled.num_rejected,
            num_computed_tokens_gpu=snap,
            finalize_multimodal=finalize,
            multimodal_outputs={"codes": {"mel": [torch.tensor(mel_rows)]}},
            input_batch=batch,
            async_chunk=False,
        )
        computed_gpu[1] = next_gpu
        out = pending.get_output()
        assert out.full_payload_token_ranges == {"spec-req": expected_range}
        acc.accumulate_full_payload_output(
            "spec-req",
            out.inter_stage_outputs[0],
            req_state,
            token_range=out.full_payload_token_ranges["spec-req"],
        )

    chunks, _, rows, _ = acc._pending_full_payload_send["spec-req"]
    assert rows["codes.mel"] == 4
    assert torch.cat(chunks["codes.mel"], dim=0).flatten().tolist() == [10, 11, 12, 13]


@pytest.mark.parametrize(
    ("num_spec_steps", "has_batch_pp", "explicit_flag", "requires_mm", "custom_state", "expected"),
    [
        (0, True, None, False, False, False),
        (3, True, None, False, False, True),
        (3, True, False, False, False, False),
        (3, False, None, False, False, False),
        (3, False, True, False, False, True),
        (3, False, True, True, False, False),
        (3, True, True, False, True, False),
    ],
)
@pytest.mark.cpu
def test_defers_postprocess_to_sample_boundary_matrix(
    num_spec_steps: int,
    has_batch_pp: bool,
    explicit_flag: bool | None,
    requires_mm: bool,
    custom_state: bool,
    expected: bool,
) -> None:
    """Deferral activates only for speculative AR base OmniModelState callers that opt in or batch-index tails."""
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    class _CustomModelState(OmniModelState):
        def run_postprocess(self, hidden_states, input_batch):  # type: ignore[override]
            return None

    assert not object.__new__(OmniGPUModelRunner)._defers_postprocess_to_sample()

    runner = object.__new__(OmniARModelRunner)
    runner.num_speculative_steps = num_spec_steps
    runner.model = SimpleNamespace(
        postprocess_batch_mrv2=(lambda **_kw: None) if has_batch_pp else None,
        postprocess_requires_multimodal_outputs=requires_mm,
        postprocess_after_spec_sample=explicit_flag,
    )
    state_cls = _CustomModelState if custom_state else OmniModelState
    runner.model_state = object.__new__(state_cls)
    runner.model_state.has_postprocess = True
    assert runner._defers_postprocess_to_sample() is expected


def _make_spec_talker_runner(mocker, model, *, async_chunk: bool):
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState
    from vllm_omni.worker.staged_writes import StagedWrites

    runner = object.__new__(OmniARModelRunner)
    state = object.__new__(OmniModelState)
    state.__dict__.update(
        model=model,
        has_postprocess=True,
        have_multimodal_outputs=True,
        has_preprocess=False,
        _static_inputs_embeds=None,
        rope_state=None,
        _mtp_state=mocker.Mock(prepare_audio_output=MagicMock(return_value=None)),
        intermediate_buffer=OmniIntermediateBuffer(3),
        prepare_attn=MagicMock(return_value={}),
    )
    for slot, req_id in enumerate(("b", "a", "prefill")):
        state.intermediate_buffer.buffers[slot] = {"req_id": req_id}

    reqs = object.__new__(RequestState)
    for attr in (
        "prefill_len",
        "num_computed_tokens",
        "prompt_len",
        "all_token_ids",
        "last_sampled_tokens",
        "total_len",
        "draft_tokens",
    ):
        setattr(reqs, attr, MagicMock())
    reqs.req_id_to_index = {"a": 1, "b": 0, "prefill": 2}
    reqs.prefill_len.np = np.array([3, 3, 6])
    reqs.num_computed_prefill_tokens = np.array([3, 3, 0])
    reqs.num_computed_tokens.gpu = torch.tensor([10, 5, 0], dtype=torch.int32)

    model_config = mocker.Mock(async_chunk=async_chunk, engine_output_type="latent", stage_id=0)
    prompt_logprobs = mocker.Mock(spec=PromptLogprobsWorker)
    prompt_logprobs.compute_prompt_logprobs.return_value = {}
    prompt_logprobs.compute_prompt_token_id_logprobs.return_value = {}
    adaptive = mocker.Mock()
    adaptive.get_num_tokens.return_value = 9

    runner.__dict__.update(
        _staged_writes=StagedWrites(),
        model=model,
        model_state=state,
        req_states=reqs,
        execute_model_state=None,
        _kv_extracted_req_ids=None,
        _omni_data_plane=None,
        num_speculative_steps=3,
        decode_query_len=4,
        speculative_config=None,
        speculator=mocker.Mock(supports_mm_inputs=False),
        adaptive_verification=adaptive,
        _propose_draft_tokens=MagicMock(),
        sampler=MagicMock(),
        rejection_sampler=MagicMock(),
        masked_token_ids=None,
        batch_sharder=None,
        pp_handler=None,
        is_last_pp_rank=True,
        use_pp=False,
        is_encoder_decoder=False,
        check_ep_fault=False,
        supports_mm_inputs=False,
        use_aux_hidden_state_outputs=False,
        lora_config=None,
        encoder_cache=None,
        pcp_manager=None,
        aux_output_connector=None,
        _hidden_state_req_ids=set(),
        main_stream=_FakeStream(),
        output_copy_stream=_FakeStream(),
        eplb=MagicMock(),
        block_tables=MagicMock(),
        model_config=model_config,
        vllm_config=mocker.Mock(model_config=model_config, kv_transfer_config=None),
        kv_connector=mocker.Mock(
            requires_step_completion=False,
            transfer_results_taker=None,
            add_kv_checksums=lambda out: out,
        ),
        prompt_logprobs_worker=prompt_logprobs,
        _forward_context=lambda *_args, **_kwargs: nullcontext(),
        kv_cache_config=mocker.Mock(kv_cache_groups=[]),
        attn_groups=[],
        prepare_attn=MagicMock(return_value=((), ())),
    )
    for name in ("finish_requests", "free_states", "add_requests", "update_requests"):
        setattr(runner, name, MagicMock())
    return runner, state, reqs


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.cpu
def test_sample_tokens_runs_deferred_postprocess_and_snapshots_gpu_progress(monkeypatch, mocker, async_chunk):
    """Run forward/sampling cycles with reused query buffers, reordered slots, and draftless deferral."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )
    from vllm_omni.model_executor.models.output_templates import OmniOutput, OwnedBatchTensor

    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
    monkeypatch.setattr(torch, "Event", lambda **_kw: _FakeEvent())
    reads, writes = [], []

    class _SpecTalker:
        gpu_resident_buffer_keys = {("hidden_states", "last")}
        mm_outputs_fresh_per_step = True

        def __call__(self, input_ids, model_intermediate_buffer, **_kwargs):
            reads.append([buf.get("hidden_states", {}).get("last") for buf in model_intermediate_buffer])
            return input_ids.float().view(-1, 1)

        @staticmethod
        def make_omni_output(hidden, *, request_token_spans, **_kwargs):
            mel = [hidden[start:end] for start, end in request_token_spans]
            return OmniOutput(hidden, {"latent": hidden, "codes": {"mel": mel}})

        @staticmethod
        def compute_logits(h):
            return h

        @staticmethod
        def postprocess_batch_mrv2(*, hidden_states, last_token_indices):
            writes.append(last_token_indices.tolist())
            return ("hidden_states", "last"), OwnedBatchTensor(hidden_states.index_select(0, last_token_indices))

    runner, state, reqs = _make_spec_talker_runner(mocker, _SpecTalker(), async_chunk=async_chunk)

    def post_update(slots, computed, _last, _counts, _tokens, _sampled, rejected, starts, *_args):
        computed[slots] += starts.diff() - rejected

    monkeypatch.setattr("vllm.v1.worker.gpu.model_runner.post_update", post_update)
    buffers = InputBuffers(3, 9, torch.device("cpu"))

    def prepare_inputs(schedule, batch_state, _desc, _loras):
        batch = InputBatch.make_dummy(3, batch_state.num_tokens, buffers, is_padding=False)
        batch.req_ids = batch_state.req_ids
        batch.idx_mapping_np = batch_state.idx_mapping_np
        batch.idx_mapping = torch.from_numpy(batch.idx_mapping_np)
        batch.num_scheduled_tokens = batch_state.num_scheduled_tokens
        batch.is_prefilling_np = batch_state.is_prefilling_np
        batch.input_ids.copy_(torch.arange(batch.num_tokens) + 10 * len(reads))
        if schedule.scheduled_spec_decode_tokens:
            batch.num_draft_tokens = 4
            batch.query_start_loc.copy_(torch.tensor([0, 2, 6, 9]))
            batch.logits_indices = torch.tensor([0, 1, 2, 3, 4, 5, 8])
        return batch

    runner.prepare_inputs = prepare_inputs
    runner._dispatch_batch_descriptor = lambda **kw: (
        BatchExecutionDescriptor(CUDAGraphMode.NONE, kw["num_toks"], 3),
        None,
    )
    scheduled = SchedulerOutput.make_empty()
    scheduled.num_scheduled_tokens = {"prefill": 3, "a": 4, "b": 4}
    scheduled.total_num_scheduled_tokens = 11
    scheduled.scheduled_spec_decode_tokens = {"a": [1, 2, 3], "b": [4, 5, 6]}
    runner.rejection_sampler.return_value = SamplerOutput(
        torch.ones(3, 4, dtype=torch.long), None, None, torch.tensor([1, 4, 0]), torch.tensor([1, 0, 0])
    )
    runner.execute_model(scheduled)
    assert not writes
    first = runner.sample_tokens(None)
    assert writes == [[0, 5, 8]]

    state.intermediate_buffer.remove_request(2)
    state.intermediate_buffer.buffers[2] = {"req_id": "c"}
    reqs.req_id_to_index["c"] = reqs.req_id_to_index.pop("prefill")
    reqs.num_computed_tokens.gpu[2] = 0
    reqs.prefill_len.np[2] = 1
    scheduled = SchedulerOutput.make_empty()
    scheduled.num_scheduled_tokens = {"b": 1, "a": 1, "c": 1}
    scheduled.total_num_scheduled_tokens = 3
    runner.sampler.return_value = SamplerOutput(
        torch.ones(3, 1, dtype=torch.long), None, None, torch.tensor([1, 1, 1]), torch.tensor([0, 0, 0])
    )
    runner.num_speculative_steps = 0
    monkeypatch.setattr(runner, "_defers_postprocess_to_sample", lambda: True)
    runner.execute_model(scheduled)
    assert reads == [[None, None, None], [torch.tensor([5.0]), torch.tensor([0.0]), None]]
    assert writes == [[0, 5, 8]]
    second = runner.sample_tokens(None)
    assert writes == [[0, 5, 8], [0, 1, 2]]
    out1, out2 = first.get_output(), second.get_output()
    for key in ("latent", "codes.mel"):
        assert [p[key].flatten().tolist() for p in out1.inter_stage_outputs] == [[0], [2, 3, 4, 5], [6, 7, 8]]
        assert [p[key].flatten().tolist() for p in out2.inter_stage_outputs] == [[10], [11], [12]]
    if not async_chunk:
        assert out1.full_payload_token_ranges == {"a": (5, 6), "b": (10, 14), "prefill": (0, 3)}
        acc = _OmniConnectorPayloadTransportMixin()
        acc._pending_full_payload_send = {}
        acc._custom_process_func = None
        for req_id, payload in zip(out1.req_ids, out1.inter_stage_outputs, strict=True):
            acc.accumulate_full_payload_output(
                req_id, payload, None, token_range=out1.full_payload_token_ranges[req_id]
            )
        assert torch.cat(acc._pending_full_payload_send["a"][0]["hidden"]).flatten().tolist() == [0]
        assert torch.cat(acc._pending_full_payload_send["b"][0]["hidden"]).flatten().tolist() == [2, 3, 4, 5]
