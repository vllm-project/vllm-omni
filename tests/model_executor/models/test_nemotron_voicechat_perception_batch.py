# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise real streaming operators, independently of a serving engine."""

import base64
import copy
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import DictConfig
from torch import nn

from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.perception import AudioPerceptionModule
from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_thinker import (
    NemotronVoiceChatThinkerForConditionalGeneration,
    slice_perception_streaming_mel,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
DEVICE = torch.device("cpu")
CACHE_KEYS = ("perception_cache_last_channel", "perception_cache_last_time", "perception_cache_last_channel_len")


@pytest.fixture
def thinker():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = NemotronVoiceChatThinkerForConditionalGeneration.__new__(
            NemotronVoiceChatThinkerForConditionalGeneration
        )
        nn.Module.__init__(model)
        model._dtype = torch.float32
        model._hidden = 16
        model._sessions = {}
        model._duplex_previous_text_tokens = {}
        model._w_text = model._w_audio = model._w_func = 1.0
        model._use_function_head = True
        model.embed_tokens = nn.Embedding(8, model._hidden)
        cfg = DictConfig(
            {
                "preprocessor": {
                    "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
                    "sample_rate": 16000,
                    "window_size": 0.025,
                    "window_stride": 0.01,
                    "n_fft": 512,
                    "features": 128,
                    "dither": 0.0,
                    "pad_to": 0,
                    "normalize": "NA",
                },
                "encoder": {
                    "_target_": "nemo.collections.asr.modules.ConformerEncoder",
                    "feat_in": 128,
                    "n_layers": 2,
                    "d_model": 32,
                    "n_heads": 4,
                    "subsampling": "dw_striding",
                    "subsampling_factor": 8,
                    "subsampling_conv_channels": 8,
                    "causal_downsampling": True,
                    "att_context_size": [5, 0],
                    "att_context_style": "chunked_limited",
                    "conv_kernel_size": 9,
                    "conv_context_size": "causal",
                    "conv_norm_type": "layer_norm",
                    "dropout": 0.0,
                    "dropout_att": 0.0,
                    "dropout_emb": 0.0,
                    "dropout_pre_encoder": 0.0,
                },
                "modality_adapter": {
                    "_target_": "nemo.collections.speechlm2.modules.perception.IdentityConnector",
                    "d_model": 32,
                },
                "output_dim": model._hidden,
            }
        )
        model.perception = AudioPerceptionModule(cfg).eval()
        model._streaming_preprocessor = model.perception.preprocessor
    try:
        yield model
    finally:
        torch.set_num_threads(threads)


def pcm(row, seq):
    t = np.arange(1280, dtype=np.float32) + (seq - 1) * 1280
    return (0.1 * np.sin(t * (0.015 + row * 0.007)) + 0.02 * row).astype("<f4")


def append(row, seq):
    return {
        "data_plane": True,
        "source_input_seq": seq,
        "payload": {
            "format": "pcm_f32le",
            "sample_rate_hz": 16000,
            "audio": base64.b64encode(pcm(row, seq).tobytes()).decode("ascii"),
        },
        "runtime_config": {
            "nvc_text_pad_id": 0,
            "nvc_prompt_token_ids": [1, 2],
            "nvc_function_sotc_id": 5,
            "nvc_function_eotc_id": 6,
        },
    }


@torch.inference_mode()
def serial_reference(model, state, row, seq):
    """Full-history singleton reference: no batched or rolling-window helpers."""
    audio = torch.from_numpy(pcm(row, seq))
    state["audio"] = torch.cat([state["audio"], audio]) if "audio" in state else audio
    processed, _ = model._streaming_preprocessor(
        input_signal=state["audio"].unsqueeze(0), length=torch.tensor([state["audio"].numel()])
    )
    encoder = model.perception.encoder
    mel, drop = slice_perception_streaming_mel(processed, seq - 1, encoder.streaming_cfg)
    caches = state.get("caches")
    if caches is None:
        caches = encoder.get_initial_cache_state(1, torch.float32, DEVICE)
    encoded, length, *next_caches = encoder.cache_aware_stream_step(
        processed_signal=mel,
        processed_signal_length=torch.tensor([mel.shape[-1]]),
        cache_last_channel=caches[0],
        cache_last_time=caches[1],
        cache_last_channel_len=caches[2],
        keep_all_outputs=True,
        drop_extra_pre_encoded=drop,
    )
    state["caches"] = next_caches
    encoded, _ = model.perception.modality_adapter(audio_signal=encoded, length=length)
    return model.perception.proj(encoded.transpose(1, 2))[0]


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_frames_and_caches_match_independent_full_history(thinker, batch):
    sessions: list[dict[str, Any]] = [{} for _ in range(batch)]
    references: list[dict[str, Any]] = [{} for _ in range(batch)]
    for seq in range(1, 81):
        # Change batch row order and occasionally leave one session paused.
        rows = list(reversed(range(batch))) if seq % 2 else list(range(batch))
        if batch > 1 and seq % 7 == 0:
            rows = rows[:-1]
        entries = [(sessions[row], append(row, sessions[row].get("last_input_seq", 0) + 1)) for row in rows]
        thinker._duplex_stable_frames(entries, DEVICE)
        for row in rows:
            actual = sessions[row]
            expected = serial_reference(thinker, references[row], row, actual["last_input_seq"])
            torch.testing.assert_close(actual["duplex_frame"], expected, atol=5e-6, rtol=3e-5)
            for key, cache in zip(CACHE_KEYS, references[row]["caches"]):
                torch.testing.assert_close(actual[key], cache, atol=5e-6, rtol=3e-5)
        assert all(s["duplex_audio"].numel() < 4 * 16000 for s in sessions)
        for key in CACHE_KEYS:
            assert len({s[key].untyped_storage().data_ptr() for s in sessions}) == batch


@pytest.mark.parametrize("repeat_session_metadata", [True, False])
def test_runner_hook_computes_once_and_scalar_fusion_reuses_it(thinker, monkeypatch, repeat_session_metadata):
    calls = []
    original = thinker.perception.encoder.cache_aware_stream_step

    def record(**kwargs):
        calls.append((kwargs["processed_signal"].shape[0], kwargs["drop_extra_pre_encoded"]))
        return original(**kwargs)

    monkeypatch.setattr(thinker.perception.encoder, "cache_aware_stream_step", record)
    buffer = {"a": {"duplex": append(0, 1)}, "b": {"additional_information": {"duplex": append(1, 1)}}}
    thinker.preprocess_batch(req_ids=["b", "absent", "a"], model_intermediate_buffer=buffer, device=DEVICE)
    assert calls == [(2, 0)]
    for row, request in enumerate(["a", "b"]):
        _, embeds, _ = thinker._preprocess_duplex(
            request_id=request, input_ids=torch.zeros(3, dtype=torch.long), info={}, duplex=append(row, 1)
        )
        assert embeds.shape == (3, thinker._hidden)
        session = thinker._sessions[request]
        assert session["nvc_function_sotc_id"] == 5
        assert session["nvc_function_eotc_id"] == 6
        assert session["function_call_active"] is False
        thinker._duplex_previous_text_tokens[request] = row + 2
    assert calls == [(2, 0)]
    for row, request in enumerate(["a", "b"]):
        packet = append(row, 2)
        if not repeat_session_metadata:
            for key in ("nvc_prompt_token_ids", "nvc_function_sotc_id", "nvc_function_eotc_id"):
                del packet["runtime_config"][key]
        buffer[request] = {"duplex": packet}
    thinker.preprocess_batch(req_ids=["a", "b"], model_intermediate_buffer=buffer, device=DEVICE)
    steady_drop = thinker.perception.encoder.streaming_cfg.drop_extra_pre_encoded
    assert calls == [(2, 0), (2, steady_drop)]
    for row, request in enumerate(["a", "b"]):
        _, embeds, _ = thinker._preprocess_duplex(
            request_id=request,
            input_ids=torch.zeros(1, dtype=torch.long),
            info={"_omni_num_computed_tokens": 3},
            duplex=buffer[request]["duplex"],
        )
        expected = thinker._fuse(torch.tensor([row + 2]), thinker._sessions[request]["duplex_frame"], torch.tensor([0]))
        torch.testing.assert_close(embeds, expected)
    assert calls == [(2, 0), (2, steady_drop)]


@pytest.mark.parametrize("num_sessions", [2, 4])
def test_mrv2_decode_hook_batches_perception_once(thinker, monkeypatch, num_sessions):
    calls = []
    original = thinker.perception.encoder.cache_aware_stream_step

    def record(**kwargs):
        calls.append(kwargs["processed_signal"].shape[0])
        return original(**kwargs)

    monkeypatch.setattr(thinker.perception.encoder, "cache_aware_stream_step", record)
    batch_calls = []
    original_batch = thinker.preprocess_batch

    def record_batch(*, req_ids, model_intermediate_buffer, device):
        batch_calls.append(list(req_ids))
        return original_batch(
            req_ids=req_ids,
            model_intermediate_buffer=model_intermediate_buffer,
            device=device,
        )

    monkeypatch.setattr(thinker, "preprocess_batch", record_batch)
    req_infos = [{"req_id": f"r{index}", "duplex": append(index, 1)} for index in range(num_sessions)]
    input_ids = torch.zeros(num_sessions, dtype=torch.long)
    input_embeds = torch.zeros(num_sessions, thinker._hidden)

    out_ids, out_embeds, updates = thinker.preprocess_decode_batch_mrv2(
        input_ids=input_ids,
        input_embeds=input_embeds,
        req_infos=req_infos,
    )

    assert batch_calls == [[f"r{index}" for index in range(num_sessions)]]
    assert calls == [num_sessions]
    assert out_ids is input_ids
    assert out_embeds.shape == (num_sessions, thinker._hidden)
    assert len(updates) == num_sessions
    assert set(thinker._sessions) == {f"r{index}" for index in range(num_sessions)}


@pytest.mark.parametrize("num_sessions", [2, 4])
def test_mrv2_prefill_hook_batches_perception_once(thinker, monkeypatch, num_sessions):
    calls = []
    original = thinker.perception.encoder.cache_aware_stream_step

    def record(**kwargs):
        calls.append(kwargs["processed_signal"].shape[0])
        return original(**kwargs)

    monkeypatch.setattr(thinker.perception.encoder, "cache_aware_stream_step", record)
    batch_calls = []
    original_batch = thinker.preprocess_batch

    def record_batch(*, req_ids, model_intermediate_buffer, device):
        batch_calls.append(list(req_ids))
        return original_batch(
            req_ids=req_ids,
            model_intermediate_buffer=model_intermediate_buffer,
            device=device,
        )

    monkeypatch.setattr(thinker, "preprocess_batch", record_batch)
    req_infos = [{"req_id": f"r{index}", "duplex": append(index, 1)} for index in range(num_sessions)]

    thinker.preprocess_batch_mrv2(req_infos=req_infos, device=DEVICE)

    assert batch_calls == [[f"r{index}" for index in range(num_sessions)]]
    assert calls == [num_sessions]
    assert set(thinker._sessions) == {f"r{index}" for index in range(num_sessions)}

    fused = []
    with torch.inference_mode():
        for info in req_infos:
            _, embeddings, _ = thinker.preprocess(torch.zeros(1, dtype=torch.long), None, **info)
            fused.append(embeddings)
        assert calls == [num_sessions]
        for index, expected in enumerate(fused):
            reference = {"req_id": f"ref{index}", "duplex": append(index, 1)}
            _, scalar, _ = thinker.preprocess(torch.zeros(1, dtype=torch.long), None, **reference)
            torch.testing.assert_close(scalar, expected)


def test_mrv2_run_preprocess_routes_appended_rows_through_prefill_hook(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from vllm_omni.worker_v2.model_states.intermediate_buffer import OmniIntermediateBuffer
    from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

    state = object.__new__(OmniModelState)
    batch_ids = []
    row_calls = []

    def preprocess_batch_mrv2(*, req_infos, device):
        batch_ids.append([info["req_id"] for info in req_infos])

    def preprocess(input_ids, input_embeds, **info):
        row_calls.append(info["req_id"])
        return input_ids, torch.zeros_like(input_embeds), {"seen": info["req_id"]}

    state.model = SimpleNamespace(
        embed_input_ids=lambda ids: torch.zeros((ids.shape[0], 4)),
        preprocess=preprocess,
        preprocess_batch_mrv2=preprocess_batch_mrv2,
        gpu_resident_buffer_keys=set(),
    )
    state.has_preprocess = True
    state._has_mtp = False
    state._decode_preprocess_is_identity = False
    state.preprocess_keeps_mm_inputs = False
    state._static_inputs_embeds = None
    state._preprocess_error = None
    state.intermediate_buffer = OmniIntermediateBuffer(4)
    state.intermediate_buffer.buffers[0] = {"req_id": "r0", "duplex": append(0, 1)}
    state.intermediate_buffer.buffers[1] = {"req_id": "r1", "duplex": append(1, 1)}
    state._stage_batched_preprocess_inputs = lambda req_indices, device: None

    input_batch = SimpleNamespace(
        idx_mapping_np=np.array([0, 1]),
        num_reqs=2,
        query_start_loc_np=np.array([0, 1, 2]),
        num_scheduled_tokens=np.array([1, 1]),
        input_ids=torch.tensor([1, 2], dtype=torch.int32),
        num_computed_tokens_np=np.array([5, 5]),
        num_tokens=2,
    )
    req_states = SimpleNamespace(prompt_len=np.array([6, 6]), num_computed_tokens_np=np.array([5, 5]))
    model_inputs = {
        "input_ids": input_batch.input_ids,
        "inputs_embeds": torch.zeros((2, 4)),
    }

    state.run_preprocess(input_batch, model_inputs, req_states)

    assert batch_ids == [["r0", "r1"]]
    assert row_calls == ["r0", "r1"]


def test_mixed_start_replay_and_finished_request_are_isolated(thinker):
    old: dict[str, Any] = {}
    thinker._duplex_stable_frames([(old, append(0, 1))], DEVICE)
    snapshot = {key: old[key].clone() for key in CACHE_KEYS}
    start: dict[str, Any] = {}
    thinker._duplex_stable_frames([(old, append(0, 1)), (start, append(1, 1))], DEVICE)
    for key in CACHE_KEYS:
        assert torch.equal(old[key], snapshot[key])
    thinker._duplex_stable_frames([(old, append(0, 2)), ({}, append(2, 1))], DEVICE)
    torch.testing.assert_close(
        old["duplex_frame"],
        serial_reference(thinker, {"audio": torch.from_numpy(pcm(0, 1)), "caches": list(snapshot.values())}, 0, 2),
    )
    thinker._sessions = {"old": old, "kept": start}
    thinker.on_requests_finished({"old"})
    assert thinker._sessions == {"kept": start}
    # A reopened model request restarts its perception clock at the new input sequence.
    reopened: dict[str, Any] = {}
    thinker._duplex_stable_frames([(reopened, append(0, 19)), (start, append(1, 2))], DEVICE)
    assert reopened["duplex_seq_base"] == 18
    assert reopened["perception_cache_last_channel_len"].tolist() == [1]


@pytest.mark.parametrize("seq,match", [(0, "backwards"), (3, "contiguous")])
def test_invalid_sequence_preserves_cache(thinker, seq, match):
    state: dict[str, Any] = {}
    thinker._duplex_stable_frames([(state, append(0, 1))], DEVICE)
    before = {key: state[key].clone() for key in CACHE_KEYS}
    with pytest.raises(ValueError, match=match):
        thinker._duplex_stable_frames([(state, append(0, seq))], DEVICE)
    for key in CACHE_KEYS:
        assert torch.equal(before[key], state[key])


def test_duplicate_session_is_rejected(thinker):
    state: dict[str, Any] = {}
    with pytest.raises(ValueError, match="duplicate session"):
        thinker._duplex_stable_frames([(state, append(0, 1)), (state, append(0, 1))], DEVICE)
    assert not state


def test_nonduplex_requests_are_not_batched(thinker):
    buffer = {"a": {"duplex": append(0, 1)}, "b": {"duplex": append(1, 1)}, "offline": {"nvc_audio": []}}
    thinker.preprocess_batch(req_ids=list(buffer), model_intermediate_buffer=buffer, device=DEVICE)
    assert set(thinker._sessions) == {"a", "b"}
    assert not torch.equal(thinker._sessions["a"]["duplex_frame"], thinker._sessions["b"]["duplex_frame"])
    before = copy.copy(thinker._sessions["a"])
    thinker.preprocess_batch(req_ids=["a"], model_intermediate_buffer=buffer, device=DEVICE)
    assert thinker._sessions["a"] == before


def test_scalar_preprocessing_works_without_batch_hook(thinker):
    _, embeds, _ = thinker._preprocess_duplex(
        request_id="a", input_ids=torch.zeros(3, dtype=torch.long), info={}, duplex=append(0, 1)
    )
    assert embeds.shape == (3, thinker._hidden)


def test_chunked_prefill_reuses_batched_perception(thinker, monkeypatch):
    calls = []
    original = thinker.perception.encoder.cache_aware_stream_step

    def record(**kwargs):
        calls.append(kwargs["processed_signal"].shape[0])
        return original(**kwargs)

    monkeypatch.setattr(thinker.perception.encoder, "cache_aware_stream_step", record)
    packet = append(0, 1)
    thinker.preprocess_batch(req_ids=["a"], model_intermediate_buffer={"a": {"duplex": packet}}, device=DEVICE)
    _, head, _ = thinker._preprocess_duplex(
        request_id="a", input_ids=torch.zeros(1, dtype=torch.long), info={}, duplex=packet
    )
    _, tail, _ = thinker._preprocess_duplex(
        request_id="a",
        input_ids=torch.zeros(2, dtype=torch.long),
        info={"_omni_num_computed_tokens": 1},
        duplex=packet,
    )
    torch.testing.assert_close(torch.cat([head, tail]), thinker._sessions["a"]["prefill_embeds"])
    assert "prompt_ids" not in thinker._sessions["a"]
    assert calls == [1]


def test_missing_cache_does_not_commit_any_batch_row(thinker):
    healthy: dict[str, Any] = {}
    broken: dict[str, Any] = {}
    thinker._duplex_stable_frames([(healthy, append(0, 1)), (broken, append(1, 1))], DEVICE)
    before = {key: healthy[key].clone() for key in CACHE_KEYS}
    del broken[CACHE_KEYS[0]]
    with pytest.raises(RuntimeError, match="cache is missing"):
        thinker._duplex_stable_frames([(healthy, append(0, 2)), (broken, append(1, 2))], DEVICE)
    assert healthy["last_input_seq"] == 1
    assert broken["last_input_seq"] == 1
    for key in CACHE_KEYS:
        assert torch.equal(healthy[key], before[key])


@pytest.mark.parametrize("fault", ["sequence", "payload", "runtime", "prompt", "function", "pad"])
def test_invalid_first_batch_does_not_publish_sessions(thinker, fault):
    packet = append(1, 1)
    if fault == "sequence":
        del packet["source_input_seq"]
    elif fault == "payload":
        packet["payload"]["audio"] = ""
    elif fault == "runtime":
        del packet["runtime_config"]
    elif fault == "prompt":
        del packet["runtime_config"]["nvc_prompt_token_ids"]
    elif fault == "function":
        del packet["runtime_config"]["nvc_function_sotc_id"]
    else:
        del packet["runtime_config"]["nvc_text_pad_id"]
    buffer = {"good": {"duplex": append(0, 1)}, "bad": {"duplex": packet}}
    with pytest.raises(ValueError):
        thinker.preprocess_batch(req_ids=list(buffer), model_intermediate_buffer=buffer, device=DEVICE)
    assert not thinker._sessions


def test_invalid_existing_runtime_does_not_advance_batch(thinker):
    buffer = {request: {"duplex": append(row, 1)} for row, request in enumerate(("a", "b"))}
    thinker.preprocess_batch(req_ids=list(buffer), model_intermediate_buffer=buffer, device=DEVICE)
    before = {request: {key: state[key].clone() for key in CACHE_KEYS} for request, state in thinker._sessions.items()}
    buffer = {request: {"duplex": append(row, 2)} for row, request in enumerate(("a", "b"))}
    del buffer["b"]["duplex"]["runtime_config"]["nvc_text_pad_id"]
    with pytest.raises(ValueError, match="metadata is incomplete"):
        thinker.preprocess_batch(req_ids=list(buffer), model_intermediate_buffer=buffer, device=DEVICE)
    for request, state in thinker._sessions.items():
        assert state["last_input_seq"] == 1
        for key in CACHE_KEYS:
            assert torch.equal(state[key], before[request][key])


def test_duplicate_request_does_not_publish_a_session(thinker):
    with pytest.raises(ValueError, match="duplicate session"):
        thinker.preprocess_batch(
            req_ids=["a", "a"], model_intermediate_buffer={"a": {"duplex": append(0, 1)}}, device=DEVICE
        )
    assert not thinker._sessions


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("length", RuntimeError, "exactly one frame"),
        ("oom", torch.OutOfMemoryError, "injected second encoder group failure"),
    ],
)
def test_later_encoder_group_failure_preserves_sessions_for_retry(thinker, monkeypatch, fault, error, message):
    thinker.preprocess_batch(
        req_ids=["old"], model_intermediate_buffer={"old": {"duplex": append(0, 1)}}, device=DEVICE
    )
    session = thinker._sessions["old"]
    before = {key: session[key].clone() for key in (*CACHE_KEYS, "duplex_frame", "duplex_audio")}
    original = thinker.perception.encoder.cache_aware_stream_step
    calls = 0

    def fail_second(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            if fault == "oom":
                raise torch.OutOfMemoryError("injected second encoder group failure")
            encoded, length, *caches = original(**kwargs)
            return encoded, length + 1, *caches
        return original(**kwargs)

    buffer = {"old": {"duplex": append(0, 2)}, "new": {"duplex": append(1, 1)}}
    with monkeypatch.context() as patch:
        patch.setattr(thinker.perception.encoder, "cache_aware_stream_step", fail_second)
        with pytest.raises(error, match=message):
            thinker.preprocess_batch(req_ids=list(buffer), model_intermediate_buffer=buffer, device=DEVICE)
    assert calls == 2
    assert session["last_input_seq"] == 1
    assert set(thinker._sessions) == {"old"}
    for key, value in before.items():
        assert torch.equal(session[key], value)
    thinker.preprocess_batch(req_ids=list(buffer), model_intermediate_buffer=buffer, device=DEVICE)
    assert thinker._sessions["old"] is session
    assert session["last_input_seq"] == 2
    assert thinker._sessions["new"]["last_input_seq"] == 1
    thinker.on_requests_finished(set(buffer))
    assert not thinker._sessions


@pytest.mark.parametrize("batch_first", [True, False])
def test_failed_prompt_fusion_preserves_prompt_for_retry(thinker, monkeypatch, batch_first):
    packet = append(0, 1)
    if batch_first:
        thinker.preprocess_batch(req_ids=["a"], model_intermediate_buffer={"a": {"duplex": packet}}, device=DEVICE)
    else:
        thinker._sessions["a"] = thinker._get_duplex_session("a", packet["runtime_config"], DEVICE)
    session = thinker._sessions["a"]
    prompt_ids = session["prompt_ids"]

    def fail_fusion(*args):
        raise RuntimeError("injected prompt fusion failure")

    with monkeypatch.context() as patch:
        patch.setattr(thinker, "_fuse", fail_fusion)
        with pytest.raises(RuntimeError, match="injected prompt fusion"):
            thinker._preprocess_duplex(
                request_id="a", input_ids=torch.zeros(3, dtype=torch.long), info={}, duplex=packet
            )
    assert session["prompt_ids"] is prompt_ids
    assert "prefill_embeds" not in session
    frame = session["duplex_frame"]
    _, embeds, _ = thinker._preprocess_duplex(
        request_id="a", input_ids=torch.zeros(3, dtype=torch.long), info={}, duplex=packet
    )
    assert embeds.shape == (3, thinker._hidden)
    assert "prompt_ids" not in session
    assert session["duplex_frame"] is frame
    assert session["last_input_seq"] == 1
