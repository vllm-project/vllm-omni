# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q3
from vllm_omni.model_executor.models.qwen3_omni.tool_speech import (
    TOOL_CALL_START_TOKEN_ID,
    spoken_span_end,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ACCEPT = 24
HIDDEN = 8
PROMPT = [151644, 872, 5, 6, 151645, 151644, 77091, 198]
EOS = 151645


class _Manager:
    connector: SimpleNamespace | None = None
    model_config: SimpleNamespace | None = None

    def __init__(self) -> None:
        self.put_req_chunk: defaultdict[str, int] = defaultdict(int)
        self.request_payload: dict[str, dict] = {}
        self._pending_streaming_prefills: dict[str, dict] = {}
        self.vllm_config = SimpleNamespace(weight_transfer_config=None, lora_config=None)
        self.config = SimpleNamespace(
            hf_config=SimpleNamespace(
                im_start_token_id=151644,
                user_token_id=872,
                talker_config=SimpleNamespace(accept_hidden_layer=ACCEPT),
                thinker_config=SimpleNamespace(audio_token_id=151675, image_token_id=151655, video_token_id=151656),
            )
        )

    def process(self, output, request, is_finished=False):
        payload = q3.thinker2talker_async_chunk(self, output, request, is_finished=is_finished)
        if payload is not None:
            self.put_req_chunk[request.external_req_id] += 1
        return payload


def _request(output_token_ids, *, history=True, max_tokens=64):
    # The native data plane keeps token history only while chunk 0 is pending.
    return SimpleNamespace(
        external_req_id="r",
        prompt_token_ids=list(PROMPT) if history else [],
        output_token_ids=list(output_token_ids) if history else [],
        all_token_ids=list(PROMPT) + list(output_token_ids) if history else [],
        output_token_count=len(output_token_ids),
        last_output_token_id=output_token_ids[-1] if output_token_ids else None,
        resumable=False,
        additional_information=None,
        sampling_params=SimpleNamespace(all_stop_token_ids={EOS}, max_tokens=max_tokens),
    )


def _embed(token_id: int) -> torch.Tensor:
    return torch.full((1, HIDDEN), float(token_id), dtype=torch.bfloat16)


def _output(token_ids, sampled=None):
    layers = {
        0: torch.cat([_embed(t) for t in token_ids]),
        ACCEPT: torch.randn(len(token_ids), HIDDEN).to(torch.bfloat16),
    }
    embed = {"tts_bos": _embed(1), "tts_eos": _embed(2), "tts_pad": _embed(3)}
    if sampled is not None:
        embed["sampled"] = sampled
    return {"hidden_states": {"layers": layers}, "embed": embed}


def _run_turn(tokens, *, publish, max_tokens=64, prefill_chunks=(len(PROMPT),), manager=None):
    manager = _Manager() if manager is None else manager
    rows, chunks, start = [], 0, 0
    for i, size in enumerate(prefill_chunks):
        last = i == len(prefill_chunks) - 1
        sampled = _embed(tokens[0]) if last else torch.empty(0, dtype=torch.bfloat16)
        request = _request(tokens[:1] if last else [], max_tokens=max_tokens)
        payload = manager.process(_output(PROMPT[start : start + size], sampled if publish else None), request)
        start += size
        if payload is not None:
            chunks += 1
            rows.extend(payload.embed.prefill[len(PROMPT) :])
    for step in range(1, len(tokens)):
        history = manager.put_req_chunk["r"] == 0
        request = _request(tokens[: step + 1], history=history, max_tokens=max_tokens)
        output = _output([tokens[step - 1]], _embed(tokens[step]) if publish else None)
        payload = manager.process(output, request)
        if payload is None:
            continue
        chunks += 1
        rows.extend(payload.embed.prefill[len(PROMPT) :] if payload.embed.prefill is not None else payload.embed.decode)
    return [int(row[0]) for row in rows], chunks, manager


@pytest.mark.parametrize(
    ("tokens", "max_tokens"),
    [
        ([11, 12, 13, EOS], 64),  # ends on a stop token
        ([11, 12, 13], 3),  # ends on the max_tokens-th token
        ([11, EOS], 64),
    ],
)
def test_sampled_stream_matches_captured_stream(tokens, max_tokens):
    late, _chunks, _manager = _run_turn(tokens, publish=False, max_tokens=max_tokens)
    early, _chunks, manager = _run_turn(tokens, publish=True, max_tokens=max_tokens)
    # The final token is never processed, so neither path feeds it to the Talker.
    assert early == late == tokens[:-1]
    assert q3._SAMPLED_TEXT_STREAM in manager.request_payload["r"]


def test_sampled_stream_sends_each_token_one_step_earlier():
    manager = _Manager()
    chunk0 = manager.process(_output(PROMPT, sampled=_embed(11)), _request([11]))
    assert chunk0 is not None  # at the prefill step, not after the next decode step
    assert torch.equal(chunk0.embed.prefill, torch.cat([_embed(t) for t in [*PROMPT, 11]]))
    # Text-only prompt: the merged prefill is all embeddings.
    assert chunk0.hidden_states is None
    assert chunk0.ids.all == [*PROMPT, 11]
    # Decode step 1 processes 11 and samples 12: it carries 12.
    chunk1 = manager.process(_output([11], sampled=_embed(12)), _request([11, 12], history=False))
    assert torch.equal(chunk1.embed.decode, _embed(12))


def test_chunked_prefill_uses_sample_of_final_chunk_only():
    early, chunks, _manager = _run_turn([11, 12, EOS], publish=True, prefill_chunks=(5, 3))
    assert early == [11, 12] and chunks == 2


@pytest.mark.parametrize("ids,tagged", [([12], True), ([11], False), ([], False), ([11, 12], False)])
def test_plain_sample_cache_id_agrees_with_published_row(ids, tagged):
    manager = _Manager()
    manager.connector = SimpleNamespace(config={"extra": {"talker_text_projection_cache": True}})
    manager.process(_output(PROMPT, sampled=_embed(11)), _request([11]))
    request = _request([11, 12], history=False)
    request.sampled_token_ids = ids
    chunk = manager.process(_output([11], sampled=_embed(12)), request)
    assert torch.equal(chunk.embed.decode, _embed(12))
    assert (chunk.embed.decode_projection_keys is not None) == tagged


@torch.inference_mode()
@pytest.mark.parametrize("transfer", [None, {"backend": "nccl"}], ids=["stage-local", "weight-transfer"])
def test_stage_zero_weight_update_changes_projection_for_same_token(transfer):
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    from tests.model_executor.models.qwen3_omni.test_qwen3_omni_talker_frames import _talker

    manager = _Manager()
    manager.connector = SimpleNamespace(config={"extra": {"talker_text_projection_cache": True}})
    manager.vllm_config.weight_transfer_config = transfer
    thinker = torch.nn.Embedding(16, HIDDEN)
    talker = _talker()
    talker.talker.text_projection = torch.nn.Linear(HIDDEN, 1, bias=False)
    talker.talker.text_projection.weight.fill_(1)
    talker._projected_text = {}
    talker._text_cache_hits = talker._text_cache_misses = talker._text_cache_bytes = 0
    talker._text_cache_max_bytes = 1024
    manager.process(_output(PROMPT, sampled=_embed(11)), _request([11]))

    config = SimpleNamespace(model_config=SimpleNamespace(quantization=None), load_config=None, lora_config=None)
    for weight in (1.0, 1.0, 3.0):
        reload_weights(config, thinker, [("weight", torch.full_like(thinker.weight, weight))], None, False)
        request = _request([11, 12], history=False)
        request.sampled_token_ids = [12]
        embedding = thinker(torch.tensor([12]))
        chunk = manager.process(_output([11], sampled=embedding), request)
        payload = {
            "embed": {"decode": chunk.embed.decode, "decode_projection_keys": chunk.embed.decode_projection_keys}
        }
        actual = talker._thinker_decode_to_talker_decode(payload, embedding.device, {})
        torch.testing.assert_close(actual, talker.talker.text_projection(embedding))
    assert talker._text_cache_hits == (1 if transfer is None else 0)
    assert talker._text_cache_misses == (2 if transfer is None else 0)


def test_terminal_first_token_keeps_captured_stream():
    manager = _Manager()
    assert manager.process(_output(PROMPT, sampled=_embed(EOS)), _request([EOS])) is None
    assert q3._SAMPLED_TEXT_STREAM not in manager.request_payload["r"]


@pytest.mark.parametrize("prefill_rows", [0, 1, 3])
def test_missing_sample_on_sampled_stream(prefill_rows):
    manager = _Manager()
    manager.process(_output(PROMPT, sampled=_embed(11)), _request([11]))
    chunk = manager.process(_output([11], sampled=_embed(12)), _request([11, 12], history=False))
    assert torch.equal(chunk.embed.decode, _embed(12))
    if not prefill_rows:
        with pytest.raises(RuntimeError, match="sample embedding missing"):
            manager.process(_output([12]), _request([11, 12], history=False))
    else:
        before = manager.put_req_chunk["r"]
        for tokens in (PROMPT[:prefill_rows], [11]):
            partial = _output(tokens, sampled=torch.empty(0))
            assert manager.process(partial, _request([11, 12], history=False)) is None
        assert manager.put_req_chunk["r"] == before
        chunk = manager.process(_output([12], sampled=_embed(13)), _request([11, 12, 13], history=False))
        assert torch.equal(chunk.embed.decode, _embed(13))


def test_spoken_span_stops_at_the_tool_call_token():
    prompt = [151644, 77091, 198]
    preface = [11, 12]
    tail = [TOOL_CALL_START_TOKEN_ID, 99, 100]
    ids = prompt + preface + tail
    assert spoken_span_end(ids, 0, len(ids)) == len(prompt) + len(preface)
    assert spoken_span_end(preface, 0, len(preface)) == len(preface)


@pytest.mark.parametrize("publish", [True, False])
def test_tool_call_token_is_not_forwarded_to_the_talker(publish):
    rows, _chunks, manager = _run_turn([11, 12, TOOL_CALL_START_TOKEN_ID, 99, EOS], publish=publish)
    # Preface stays in both publication modes. The marker and everything after it do not.
    assert rows == [11, 12]
    assert manager.request_payload["r"].get(q3._TOOL_SPEECH_CUT) is True


def test_captured_tool_step_still_forwards_the_preceding_token():
    manager = _Manager()
    spoken = _request([11, 12, TOOL_CALL_START_TOKEN_ID])
    spoken.resumable = True
    payload = q3._construct_thinker2talker_streaming_input_async_chunk(
        False, spoken, _embed(12), torch.randn(1, HIDDEN).to(torch.bfloat16), manager
    )
    assert payload is not None and payload.embed is not None
    assert torch.equal(payload.embed.decode, _embed(12))
    assert manager.request_payload["r"].get(q3._TOOL_SPEECH_CUT) is True
    following = _request([11, 12, TOOL_CALL_START_TOKEN_ID, 99])
    following.resumable = True
    assert (
        q3._construct_thinker2talker_streaming_input_async_chunk(
            False, following, _embed(TOOL_CALL_START_TOKEN_ID), torch.randn(1, HIDDEN).to(torch.bfloat16), manager
        )
        is None
    )


@pytest.mark.parametrize("publish", [True, False])
def test_native_tool_only_turn_skips_talker_prefill_until_terminal(publish):
    manager = _Manager()
    manager.model_config = SimpleNamespace(supports_native_mrv2_data_plane=True)
    tokens = [TOOL_CALL_START_TOKEN_ID, 99, EOS]
    rows, chunks, _ = _run_turn(tokens, publish=publish, prefill_chunks=(5, 3), manager=manager)
    assert rows == [] and chunks == 0
    assert "r" not in manager.request_payload
    terminal = manager.process({}, _request(tokens), is_finished=True)
    assert terminal.embed is None and terminal.meta.finished and terminal.meta.skip_generation
    full = q3.thinker2talker_full_payload(manager, {}, _request(tokens))
    assert full == q3.to_dict(terminal)


@pytest.mark.parametrize("publish", [True, False])
def test_one_preface_token_is_kept_when_chunk_zero_samples_the_marker(publish):
    manager = _Manager()
    manager.model_config = SimpleNamespace(supports_native_mrv2_data_plane=True)
    rows, _chunks, manager = _run_turn([11, TOOL_CALL_START_TOKEN_ID, 99, EOS], publish=publish, manager=manager)
    assert rows == [11]
    assert manager.request_payload["r"].get(q3._TOOL_SPEECH_CUT) is True


@pytest.mark.parametrize("publish", [True, False])
def test_tool_call_as_the_first_token_forwards_no_speech(publish):
    rows, _chunks, manager = _run_turn([TOOL_CALL_START_TOKEN_ID, 99, EOS], publish=publish)
    # Prompt prefill goes out so chunk_id can advance. No generated token does.
    assert rows == []
    assert manager.request_payload["r"].get(q3._TOOL_SPEECH_CUT) is True


@pytest.mark.parametrize("consumed", [False, True])
@pytest.mark.parametrize("first_chunk", [False, True])
@pytest.mark.parametrize("preface", [[], [11, 12]])
def test_speculative_tool_span_keeps_only_spoken_rows(consumed, first_chunk, preface):
    manager = _Manager()
    if first_chunk:
        assert manager.process(_output(PROMPT), _request([11])) is None
    else:
        manager.put_req_chunk["r"] = 1

    span = preface + [TOOL_CALL_START_TOKEN_ID, 99]
    history = ([] if first_chunk else [10]) + span + ([100] if consumed else [])
    delta = span[1:] + [100] if consumed else span[int(first_chunk) :]
    payload = {
        "hidden_states": {"layers": {0: torch.cat([_embed(t) for t in span])}},
        "ids": {"output": span},
        "meta": {"decode_span": True, "consumed_input_span": consumed, "committed_token_count": len(span)},
    }
    output = q3.thinker2talker_async_chunk(manager, payload, _request(history), new_token_ids=delta)
    assert manager.request_payload["r"].get(q3._TOOL_SPEECH_CUT) is True
    if first_chunk:
        assert output is not None
        assert output.ids.all == PROMPT + preface[:1]
        assert output.embed.prefill.shape[0] == len(PROMPT) + min(1, len(preface))
        assert output.embed.decode.shape[0] == max(0, len(preface) - 1)
        if preface:
            assert torch.equal(output.embed.prefill[-1:], _embed(preface[0]))
            assert torch.equal(output.embed.decode, _embed(preface[1]))
        # The prompt's accept-hidden rows survive marking the speech cut.
        assert output.hidden_states.output.shape[0] == len(PROMPT)
    elif preface:
        assert output.ids.output == preface
        assert output.meta.committed_token_count == len(preface)
        assert output.embed.decode_token_start == 1
        assert output.embed.decode_token_end == 1 + len(preface)
        assert torch.equal(output.embed.decode, torch.cat([_embed(t) for t in preface]))
    else:
        assert output is None

    # Later chunks need not contain the marker: their JSON is still not speech.
    following = {
        "hidden_states": {"layers": {0: _embed(100)}},
        "ids": {"output": [100]},
        "meta": {"decode_span": True, "consumed_input_span": consumed, "committed_token_count": 1},
    }
    assert (
        q3.thinker2talker_async_chunk(
            manager, following, _request(history + [101]), is_finished=True, new_token_ids=[101]
        )
        is None
    )


def test_cleanup_lets_the_same_external_id_speak_again():
    import threading

    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
        _OmniConnectorPayloadTransportMixin,
    )
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import _OmniConnectorRuntimeMixin

    def _make_runtime(payloads: dict, put_req_chunk: dict | None = None):
        return SimpleNamespace(
            _lock=threading.Lock(),
            _pending_full_payload_send={},
            _drop_full_payload_token_end=lambda _req_id: None,
            _cleanup_recv_delivery_state=lambda _req_id: None,
            _request_ids_mapping={},
            _pending_save_counts={},
            _deferred_send_cleanup=set(),
            _put_req_chunk={} if put_req_chunk is None else put_req_chunk,
            _send_side_request_payload=payloads,
            _code_prompt_token_ids={},
            _qwen3_tts_emitted_frames={},
            _cached_ic={},
            _ramp_chunk_count={},
            _adaptive_states={},
        )

    _rows, _chunks, manager = _run_turn([11, 12, TOOL_CALL_START_TOKEN_ID, 99, EOS], publish=True)
    assert manager.request_payload["r"].get(q3._TOOL_SPEECH_CUT) is True
    retained = {"ext": {q3._TOOL_SPEECH_CUT: True}}
    _OmniConnectorRuntimeMixin.cleanup_finished_request(_make_runtime(retained), "ext")
    assert "ext" not in retained
    deferred = {"ext": {q3._TOOL_SPEECH_CUT: True}}
    transport = SimpleNamespace(
        _lock=threading.Lock(),
        _pending_save_counts={"ext": 1},
        _deferred_send_cleanup={"ext"},
        _put_req_chunk={},
        _send_side_request_payload=deferred,
        _code_prompt_token_ids={},
        _qwen3_tts_emitted_frames={},
        _cached_ic={},
        _ramp_chunk_count={},
        _adaptive_states={},
    )
    _OmniConnectorPayloadTransportMixin._decrement_pending_save_count(transport, "ext")
    assert "ext" not in deferred
    _OmniConnectorRuntimeMixin.cleanup_finished_request(
        _make_runtime(manager.request_payload, manager.put_req_chunk), "r"
    )
    assert "r" not in manager.request_payload
    rows, _chunks, manager = _run_turn([11, 12, EOS], publish=True, manager=manager)
    assert rows == [11, 12]
    assert q3._TOOL_SPEECH_CUT not in manager.request_payload.get("r", {})


def test_duplex_verification_skips_only_the_already_published_seed():
    manager = _Manager()
    assert manager.process(_output(PROMPT, sampled=_embed(11)), _request([11])) is not None
    tokens = [11]
    for span, delta in [([11, 11, 12], [11, 12]), ([14, 15], [14, 15])]:
        # Partial recompute before and after the first verifier span.
        replay = _output(PROMPT, sampled=_embed(0)[:0])
        assert manager.process(replay, _request(tokens, history=False)) is None
        if len(tokens) > 1:
            tokens.append(13)
            resumed = manager.process(_output(PROMPT, sampled=_embed(13)), _request(tokens, history=False))
            assert torch.equal(resumed.embed.decode, _embed(13))
        tokens.extend(delta)
        output = _output(span)
        output.update(
            meta={"decode_span": True, "committed_token_count": len(span), "has_seed_row": len(span) > len(delta)},
            ids={"output": span},
        )
        req = _request(tokens, history=False)
        req.sampled_token_ids = delta
        payload = manager.process(output, req)
        assert payload.ids.output == delta
        assert torch.equal(payload.embed.decode, torch.cat([_embed(t) for t in delta]))


def test_staged_prompt_keeps_the_sampled_stream_and_does_not_repeat_the_prompt():
    manager = _Manager()
    data = _output(PROMPT, _embed(31))
    layers = data["hidden_states"]["layers"]
    rows = q3._merge_talker_prefill_rows(layers[0], layers[ACCEPT], PROMPT, manager.config.hf_config)
    initial = manager.process({"embed": {"prefill": rows}, "meta": {"prefill_fragment": True}}, _request([]))
    assert initial.meta.prefill_fragment
    assert torch.equal(initial.embed.prefill, rows)
    second = manager.process(data, _request([31], history=False))
    expected = _Manager().process(data, _request([31]))
    assert second.ids == expected.ids
    assert torch.equal(torch.cat([initial.embed.prefill, second.embed.prefill]), expected.embed.prefill)
    assert torch.equal(second.embed.tts_bos, expected.embed.tts_bos)
    assert torch.equal(second.embed.tts_eos, expected.embed.tts_eos)
    assert torch.equal(second.embed.tts_pad, expected.embed.tts_pad)
    assert second.meta.prefill_holds_accept_hidden
    following = manager.process(_output([31], sampled=_embed(32)), _request([31, 32], history=False))
    assert torch.equal(following.embed.decode, _embed(32))


def test_prompt_transfer_publishes_only_selected_request_rows(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_omni.prompt_transfer import (
        PromptTransfer,
        bind_embeddings,
        publish_prompt,
    )

    config = _Manager().config.hf_config
    config.assistant_token_id = 77091
    model = SimpleNamespace(config=config, tts_tokens=torch.zeros(1))
    text = SimpleNamespace(prompt_token_ids=PROMPT)
    media = SimpleNamespace(prompt_token_ids=[*PROMPT[:2], 151655, *PROMPT[3:]])
    batch = SimpleNamespace(req_ids=["text", "media"], query_start_loc_np=[0, 8, 16])
    sent = []
    plane = SimpleNamespace(
        prompt_transfer_candidate=lambda key, n: media if key == "media" else text,
        enqueue_prompt_transfer=lambda entries, ready: sent.extend(entries),
    )
    embeds = torch.arange(16 * HIDDEN, dtype=torch.float32).view(16, HIDDEN)
    hidden = -embeds
    expected = q3._merge_talker_prefill_rows(embeds[8:], hidden[8:], media.prompt_token_ids, config)
    empty = torch.empty_like
    monkeypatch.setattr(torch, "empty_like", lambda t, *, device=None, pin_memory=False: empty(t, device=device))
    monkeypatch.setattr(
        torch.accelerator, "current_stream", lambda: SimpleNamespace(record_event=lambda: torch.Event(device="cpu"))
    )
    with PromptTransfer(model)(plane, batch):
        bind_embeddings(embeds)
        publish_prompt(hidden, hidden.clone())
    publish_prompt(hidden, hidden.clone())
    embeds.zero_()
    hidden.zero_()
    [(source, data)] = sent
    assert source is media
    assert torch.equal(data["embed"]["prefill"], expected)
