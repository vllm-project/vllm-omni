# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HaruRuntime step protocol on a tiny stand-in model (CPU): prompt spans, live frames, ordering, release."""

from __future__ import annotations

import base64
import gc
import weakref
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from tests.helpers.duplex_scheduler import duplex_append, make_engine_duplex_scheduler
from tests.model_executor.models.haru.conftest import EOS, TINY_SPEC, build_tiny_codec
from vllm_omni.model_executor.models.haru import runtime as runtime_module
from vllm_omni.model_executor.models.haru.haru import AudioProjector, HaruForConditionalGeneration
from vllm_omni.model_executor.models.haru.meanflow_head import MeanFlowHead
from vllm_omni.model_executor.models.haru.model_state import HaruModelState
from vllm_omni.model_executor.models.haru.prompt import prompt_length
from vllm_omni.model_executor.models.haru.runtime import HaruRuntime
from vllm_omni.worker.model_states import init_omni_model_state
from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
from vllm_omni.worker.omni_sampler import sample_with_output

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HIDDEN, VOCAB = 8, 16
CARD = "be brief"


class _Backbone(nn.Module):
    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.embedding = embedding

    def embed_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids)


class _TinyHaru(HaruForConditionalGeneration):
    """Keep Haru's hooks and replace the checkpoint's network with tiny CPU modules."""

    def __init__(self):
        nn.Module.__init__(self)
        torch.manual_seed(0)
        self.haru_config = TINY_SPEC
        self.embedding = nn.Embedding(VOCAB, HIDDEN)
        self.model = _Backbone(self.embedding)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.logits_processor = lambda lm_head, hidden: lm_head(hidden)
        self.model_audio_proj = AudioProjector(TINY_SPEC.latent_dim, HIDDEN)
        self.user_audio_proj = AudioProjector(TINY_SPEC.latent_dim, HIDDEN)
        self.head = MeanFlowHead(TINY_SPEC.head)
        self.codec = build_tiny_codec()
        self.register_buffer("latent_scale", torch.ones(()))
        self.register_buffer("latent_bias", torch.zeros(()))


class _Encoding:
    def __init__(self, ids: list[int]):
        self.ids = ids


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> _Encoding:
        return _Encoding([1] * len(text.split()))


PROMPT_LEN = prompt_length(_Tokenizer(), CARD, 0, False, TINY_SPEC.frame_samples)


@pytest.fixture
def tiny_haru(monkeypatch) -> _TinyHaru:
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tokenizer())
    model = _TinyHaru()
    model.runtime = HaruRuntime(model, model_path="unused")
    return model


@pytest.fixture
def runtime(tiny_haru: _TinyHaru) -> HaruRuntime:
    return tiny_haru.runtime


def _frame(value: float = 0.0) -> dict[str, object]:
    pcm = np.full(TINY_SPEC.frame_samples, value, dtype=np.float32)
    return {"audio": base64.b64encode(pcm.tobytes()).decode()}


def _info(request_id: str, computed: int, prompt_len: int, *, first: bool = False, seed: int = 7) -> dict:
    duplex: dict[str, object] = {"payload": _frame(0.1)}
    if first:
        duplex["runtime_config"] = {"haru": {"system_prompt": CARD, "seed": seed}}
    return {
        "request_id": request_id,
        "_omni_num_computed_tokens": computed,
        "_omni_prompt_len": prompt_len,
        "duplex": duplex,
    }


def _step(runtime: HaruRuntime, rows: list[tuple[str, int, dict]], token: int = 3) -> dict:
    """One engine step: add_row per request -> logits -> sampled tokens -> post-sample audio."""
    runtime.begin_step()
    embeds = [runtime.add_row(torch.zeros(span, dtype=torch.long), None, info) for _, span, info in rows]
    hidden = torch.stack([e[-1] for e in embeds])
    logits = runtime.adjust_logits(hidden, torch.zeros(len(rows), VOCAB))
    assert logits.dtype == torch.float32
    runtime.record_sampled([[token] for _ in rows])
    # A separate MRv2 test covers vLLM's sampled-token counts and discarded rows.
    return runtime.finish_step([request_id for request_id, _, _ in rows], [])


def test_prompt_then_live_frames_each_return_one_audio_frame(runtime: HaruRuntime) -> None:
    prompt_len = PROMPT_LEN  # card only: no reference, no opening turn
    out = _step(runtime, [("r1", prompt_len, _info("r1", 0, prompt_len, first=True))])
    assert out["meta"]["req_id"] == ["r1"]
    (audio,) = out["model_outputs"]
    assert audio.shape == (TINY_SPEC.frame_samples,) and audio.abs().max() <= 1.0
    assert int(out["sr"][0]) == TINY_SPEC.sample_rate

    for computed in (prompt_len, prompt_len + 1):
        out = _step(runtime, [("r1", 1, _info("r1", computed, computed + 1))])
        assert [a.shape[0] for a in out["model_outputs"]] == [TINY_SPEC.frame_samples]


def test_a_prompt_chunk_that_does_not_reach_the_end_emits_no_audio(runtime: HaruRuntime) -> None:
    out = _step(runtime, [("r1", 1, _info("r1", 0, PROMPT_LEN, first=True))])
    assert out["model_outputs"] == [] and out["meta"]["req_id"] == []


def test_sessions_with_the_same_seed_and_input_produce_the_same_audio(runtime: HaruRuntime) -> None:
    rows = [(rid, PROMPT_LEN, _info(rid, 0, PROMPT_LEN, first=True, seed=5)) for rid in ("a", "b")]
    first = _step(runtime, rows)
    torch.testing.assert_close(first["model_outputs"][0], first["model_outputs"][1])
    live = _step(runtime, [(rid, 1, _info(rid, PROMPT_LEN, PROMPT_LEN + 1)) for rid in ("a", "b")])
    torch.testing.assert_close(live["model_outputs"][0], live["model_outputs"][1])


def test_out_of_order_or_lost_conversations_fail_loudly(runtime: HaruRuntime) -> None:
    _step(runtime, [("r1", PROMPT_LEN, _info("r1", 0, PROMPT_LEN, first=True))])
    runtime.begin_step()
    with pytest.raises(RuntimeError, match="out of order"):
        runtime.add_row(torch.zeros(1, dtype=torch.long), None, _info("r1", PROMPT_LEN + 2, PROMPT_LEN + 3))
    with pytest.raises(RuntimeError, match="lost its state"):
        runtime.add_row(torch.zeros(1, dtype=torch.long), None, _info("unknown", 4, 5))
    with pytest.raises(RuntimeError, match="exactly one position"):
        runtime.add_row(torch.zeros(2, dtype=torch.long), None, _info("r1", PROMPT_LEN, PROMPT_LEN + 2))


def test_release_drops_the_conversation_state(runtime: HaruRuntime) -> None:
    _step(runtime, [("r1", PROMPT_LEN, _info("r1", 0, PROMPT_LEN, first=True))])
    runtime.release({"r1"})
    runtime.begin_step()
    with pytest.raises(RuntimeError, match="lost its state"):
        runtime.add_row(torch.zeros(1, dtype=torch.long), None, _info("r1", PROMPT_LEN, PROMPT_LEN + 1))


@pytest.mark.parametrize("teardown", ["finish", "preempt"])
@pytest.mark.parametrize("arrival", ["queued", "parked"])
def test_haru_next_frame_after_duplex_row_release(tiny_haru, tmp_path, mocker, monkeypatch, arrival, teardown) -> None:
    """Reclaim the only runner row, resume the same conversation, then tear it down."""
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64, max_num_seqs=1)
    rows = {"s": 0}
    runner = object.__new__(OmniGPUModelRunner)
    runner.model = tiny_haru
    runner.model_state = object.__new__(HaruModelState)
    runner.model_state.model = tiny_haru
    runner.model_state._mtp_state = mocker.Mock()
    buffer = OmniIntermediateBuffer(max_num_reqs=1)
    runner.model_state.intermediate_buffer = buffer
    runner.req_states = SimpleNamespace(req_id_to_index=rows)
    runner.pooling_runner = runner.speculator = None
    monkeypatch.setattr(runner, "_remove_request", rows.pop)

    def complete_frame(step) -> None:
        sched.update_from_output(
            step,
            ModelRunnerOutput(
                req_ids=["s"], sampled_token_ids=[[3]], logprobs=None, prompt_logprobs_dict={}, pooler_output=[]
            ),
        )

    sched.add_request(duplex_append("s", PROMPT_LEN))
    first = sched.schedule()
    assert first.num_scheduled_tokens == {"s": PROMPT_LEN}
    buffer.add_request(0, first.scheduled_new_reqs[0])
    _step(tiny_haru.runtime, [("s", PROMPT_LEN, _info("s", 0, PROMPT_LEN, first=True))])
    conversation = tiny_haru.runtime._conversations["s"]
    if arrival == "queued":
        sched.add_request(duplex_append("s", 1))
    complete_frame(first)
    assert sched.num_waiting_for_streaming_input == int(arrival == "parked")
    if arrival == "parked":
        sched.add_request(duplex_append("s", 1))

    resumed = sched.schedule()
    assert resumed.preempted_req_ids == {"s"}
    assert not resumed.finished_req_ids
    (request,) = resumed.scheduled_new_reqs
    assert request.req_id == "s" and request.num_computed_tokens == PROMPT_LEN
    assert resumed.num_scheduled_tokens == {"s": 1}
    runner.finish_requests(resumed)
    assert not rows
    assert not buffer.req_id_to_index
    rows["s"] = 0
    buffer.add_request(0, request)
    info = _info("s", request.num_computed_tokens, PROMPT_LEN + 1)
    reply = _step(tiny_haru.runtime, [("s", 1, info)])
    assert [frame.shape[0] for frame in reply["model_outputs"]] == [TINY_SPEC.frame_samples]
    assert tiny_haru.runtime._conversations["s"] is conversation
    runner.model_state._mtp_state.suspend_audio.assert_called_once_with("s", 0)
    assert resumed.parked_duplex_req_ids == {"s"}

    if teardown == "finish":
        end = duplex_append("s", 1)
        end.resumable = False
        sched.add_request(end)
        complete_frame(resumed)
    else:
        sched.reset_prefix_cache(reset_running_requests=True)
    last = sched.schedule()
    assert not last.parked_duplex_req_ids
    assert last.finished_req_ids == ({"s"} if teardown == "finish" else set())
    assert last.preempted_req_ids == ({"s"} if teardown == "preempt" else set())
    runner.finish_requests(last)
    assert not rows
    assert "s" not in tiny_haru.runtime._conversations


def test_rows_without_a_conversation_use_plain_token_embeddings(runtime: HaruRuntime) -> None:
    runtime.begin_step()
    ids = torch.tensor([1, 2, 3])
    embeds = runtime.add_row(ids, None, {"request_id": "warmup", "_omni_num_computed_tokens": 0, "_omni_prompt_len": 3})
    torch.testing.assert_close(embeds, runtime._model.embedding(ids))
    runtime.adjust_logits(torch.zeros(1, HIDDEN), torch.zeros(1, VOCAB))
    runtime.record_sampled([[EOS]])
    assert runtime.finish_step(["warmup"], [])["model_outputs"] == []


def test_mismatched_step_rows_are_rejected(runtime: HaruRuntime) -> None:
    runtime.begin_step()
    runtime.add_row(torch.zeros(2, dtype=torch.long), None, _info("r1", 0, PROMPT_LEN, first=True))
    with pytest.raises(RuntimeError, match="logit rows"):
        runtime.adjust_logits(torch.zeros(2, HIDDEN), torch.zeros(2, VOCAB))


def test_a_sampling_row_the_engine_discards_fails_loudly(runtime: HaruRuntime) -> None:
    runtime.begin_step()
    embeds = runtime.add_row(torch.zeros(PROMPT_LEN, dtype=torch.long), None, _info("r1", 0, PROMPT_LEN, first=True))
    runtime.adjust_logits(embeds[-1:], torch.zeros(1, VOCAB))
    runtime.record_sampled([[3]])
    with pytest.raises(RuntimeError, match="discarded the sampled frame"):
        runtime.finish_step(["r1"], [0])


def test_a_chunked_prompt_emits_audio_only_after_its_last_chunk(runtime: HaruRuntime) -> None:
    first_chunk = PROMPT_LEN - 1
    out = _step(runtime, [("r1", first_chunk, _info("r1", 0, PROMPT_LEN, first=True))])
    assert out["model_outputs"] == []
    out = _step(runtime, [("r1", 1, _info("r1", first_chunk, PROMPT_LEN))])
    assert [a.shape[0] for a in out["model_outputs"]] == [TINY_SPEC.frame_samples]
    out = _step(runtime, [("r1", 1, _info("r1", PROMPT_LEN, PROMPT_LEN + 1))])
    assert [a.shape[0] for a in out["model_outputs"]] == [TINY_SPEC.frame_samples]


def test_mrv2_sampling_emits_audio_and_preserves_conversations(tiny_haru: _TinyHaru) -> None:
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.float32,
            enable_prompt_embeds=False,
            supports_multimodal_inputs=False,
            get_inputs_embeds_size=lambda: HIDDEN,
            max_model_len=2 * PROMPT_LEN,
            uses_mrope=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=2 * PROMPT_LEN),
        cache_config=SimpleNamespace(mamba_cache_mode="none", use_kda_recoverssm=False, enable_prefix_caching=False),
        num_spec_tokens_for_verification=0,
        use_flashinfer_replayssm=False,
        use_replayssm_trackers=False,
    )
    state = init_omni_model_state(config, tiny_haru, None, torch.device("cpu"))
    runner = SimpleNamespace(model_state=state, batch_sharder=None, masked_token_ids=None)
    standard_sample = partial(GPUModelRunner.sample, runner)

    def run_step(req_ids, slots, spans, computed, sampled_ids):
        starts = np.cumsum([0, *spans])
        num_tokens = int(starts[-1])
        input_ids = torch.zeros(num_tokens, dtype=torch.long)
        batch = SimpleNamespace(
            req_ids=req_ids,
            idx_mapping_np=np.array(slots),
            num_reqs=len(req_ids),
            num_tokens=num_tokens,
            num_draft_tokens=0,
            input_ids=input_ids,
            num_scheduled_tokens=np.array(spans),
            query_start_loc_np=starts,
            logits_indices=torch.from_numpy(starts[1:] - 1),
        )
        req_states = SimpleNamespace(prompt_len=[PROMPT_LEN, PROMPT_LEN], num_computed_tokens=computed)
        keep = torch.tensor([int(computed[slot] + span >= PROMPT_LEN) for slot, span in zip(slots, spans, strict=True)])

        def sample(logits, input_batch):
            assert input_batch is batch
            assert logits.shape == (len(req_ids), VOCAB)
            return SamplerOutput(torch.tensor(sampled_ids).unsqueeze(1), None, None, keep, torch.zeros_like(keep))

        inputs = {"input_ids": input_ids}
        state.run_preprocess(batch, inputs, req_states)
        custom_sampler = state.custom_sampler(sample)
        runner.sampler = sample if custom_sampler is None else custom_sampler[0]
        result = sample_with_output(runner.sampler, standard_sample, inputs["inputs_embeds"], batch, req_states, None)
        return result.multimodal_outputs or {}

    for slot, req_id in enumerate(("a", "b")):
        info = _info(req_id, 0, PROMPT_LEN, first=True, seed=slot + 7)
        request = SimpleNamespace(req_id=req_id, mm_features=[], model_intermediate_buffer=info)
        state.add_request(slot, request)

    with torch.inference_mode():
        partial_prompt = run_step(["a"], [0], [PROMPT_LEN - 1], [0, 0], [9])
        assert not partial_prompt.get("model_outputs")

        first = run_step(["a"], [0], [1], [PROMPT_LEN - 1, 0], [3])
        assert first["meta"]["req_id"] == ["a"]

        # A's live frame needs the previous sample even though B is still in prefill.
        mixed = run_step(["a", "b"], [0, 1], [1, PROMPT_LEN - 1], [PROMPT_LEN, 0], [3, 9])
        assert mixed["meta"]["req_id"] == ["a"]
        assert len(mixed["model_outputs"]) == 1
        assert tiny_haru.runtime._conversations["b"].token is None

        # B finishes prefill in the opposite order from the runner's request slots.
        reordered = run_step(["b", "a"], [1, 0], [1, 1], [PROMPT_LEN + 1, PROMPT_LEN - 1], [4, 2])
        assert reordered["meta"]["req_id"] == ["b", "a"]
        assert reordered["meta"]["sparse_audio"] == ["1"]
        assert [audio.shape for audio in reordered["model_outputs"]] == [(TINY_SPEC.frame_samples,)] * 2
        assert [sr.item() for sr in reordered["sr"]] == [TINY_SPEC.sample_rate] * 2
        assert tiny_haru.runtime._conversations["a"].token.item() == 2
        token_b = tiny_haru.runtime._conversations["b"].token
        assert token_b is not None and token_b.item() == 4

        next_frame = run_step(["b"], [1], [1], [PROMPT_LEN + 2, PROMPT_LEN], [3])
        assert next_frame["meta"]["req_id"] == ["b"]


def test_dropped_haru_model_frees_runtime_and_graphs_without_gc(monkeypatch) -> None:
    """Dropping the owning Haru model must release HaruRuntime and attached graphs immediately."""
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tokenizer())
    model = _TinyHaru()
    model.runtime = HaruRuntime(model, model_path="unused")

    class _FakeGraph:
        pass

    model.runtime._codec_pool = SimpleNamespace(graph=_FakeGraph())
    model_ref = weakref.ref(model)
    runtime_ref = weakref.ref(model.runtime)
    graph_ref = weakref.ref(model.runtime._codec_pool.graph)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert model_ref() is None
        assert runtime_ref() is None
        assert graph_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_haru_runtime_raises_reference_error_when_model_dropped(monkeypatch) -> None:
    """Holding HaruRuntime alone must not keep the owning model alive."""
    monkeypatch.setattr(runtime_module, "load_tokenizer", lambda _path: _Tokenizer())
    model = _TinyHaru()
    runtime = HaruRuntime(model, model_path="unused")
    model.runtime = runtime

    model_ref = weakref.ref(model)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert model_ref() is None
    finally:
        if was_enabled:
            gc.enable()

    with pytest.raises(ReferenceError):
        _ = runtime._model

    class _NoWeakRef:
        __slots__ = ()

    with pytest.raises(TypeError):
        HaruRuntime(_NoWeakRef(), model_path="unused")
