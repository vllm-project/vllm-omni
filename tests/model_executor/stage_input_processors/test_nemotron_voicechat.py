# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
    _FULL_PAYLOAD_REPLACE_KEYS,
    talker2code2wav_full_payload,
    talker2code2wav_token_only,
    thinker2talker_token_only,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PAD = 12


def _thinker_output(prompt_len: int, generated: list[int]):
    return SimpleNamespace(
        finished=True,
        prompt_token_ids=list(range(100, 100 + prompt_len)) + [_PAD],
        additional_information=None,
        outputs=[SimpleNamespace(token_ids=generated, cumulative_token_ids=None)],
    )


def test_thinker2talker_builds_pad_prompt_timeline() -> None:
    generated = [7, 8, 9, 10]
    inputs = thinker2talker_token_only([_thinker_output(prompt_len=5, generated=generated)])
    assert len(inputs) == 1
    prompt = inputs[0]
    # 1-token placeholder prompt; the timeline rides additional_information.
    assert prompt["prompt_token_ids"] == [0]
    info = prompt["additional_information"]
    assert info["nvc_logical_prompt_len"] == 5
    assert info["nvc_frame_count"] == 4
    assert info["nvc_text_timeline"] == [_PAD] * 5 + generated


def test_thinker2talker_skips_unfinished() -> None:
    out = _thinker_output(3, [1])
    out.finished = False
    assert thinker2talker_token_only([out]) == []


def test_full_payload_trims_prompt_region_rows() -> None:
    # Rows correspond to timeline steps t=1..T-1; with prompt_len P the NeMo
    # trim keeps rows for t >= P, i.e. row index P-1 onward.
    prompt_len = 4
    frames, q = 10, 31
    codes = torch.arange(frames * q, dtype=torch.long).reshape(frames, q) % 1024
    request = SimpleNamespace(
        additional_information={
            "codes": {"audio": codes},
            "nvc_logical_prompt_len": prompt_len,
        },
        additional_information_cpu=None,
    )
    payload = talker2code2wav_full_payload(request=request, is_finished=True)
    assert payload.codes.audio.shape == (frames - (prompt_len - 1), q)
    assert torch.equal(payload.codes.audio, codes[prompt_len - 1 :])
    assert bool(payload.meta.finished)


def test_full_payload_without_codes_is_empty_finished() -> None:
    # The sync producer must never emit a meta-only "pending" struct (it would
    # be shipped as the real payload); with no codes it ships an empty finished
    # payload regardless of the request's is_finished flag.
    payload = talker2code2wav_full_payload(request=SimpleNamespace(), is_finished=False)
    assert payload is not None
    assert bool(payload.meta.finished)
    assert payload.codes.audio.numel() == 0


def test_full_payload_replace_semantics_declared() -> None:
    # Full-sequence tensors must REPLACE in the accumulator, not concatenate.
    # The AR runner flattens nested payloads before accumulation, so the
    # flattened "codes.audio" key is the one that matters.
    assert "codes.audio" in _FULL_PAYLOAD_REPLACE_KEYS
    assert "codes" in _FULL_PAYLOAD_REPLACE_KEYS


def test_full_payload_reads_prompt_len_from_pooling_meta() -> None:
    """The request info may not carry the prompt length; the talker output does.

    Observed with the Nemotron offline example: ``request.additional_information``
    arrives as a serialized payload object, so a dict-only lookup returns None,
    while the talker's own output meta carries ``meta.nvc_logical_prompt_len``.
    """
    prompt_len, frames, q = 4, 10, 31
    codes = torch.arange(frames * q, dtype=torch.long).reshape(frames, q) % 1024
    request = SimpleNamespace(additional_information=None, additional_information_cpu=None)
    pooling_output = {
        "codes.audio": codes,
        "meta.nvc_logical_prompt_len": torch.tensor([prompt_len], dtype=torch.long),
    }
    payload = talker2code2wav_full_payload(request=request, pooling_output=pooling_output, is_finished=True)
    assert payload.codes.audio.shape == (frames - (prompt_len - 1), q)
    assert torch.equal(payload.codes.audio, codes[prompt_len - 1 :])


def test_full_payload_reads_prompt_len_from_cpu_info() -> None:
    """A non-empty earlier info dict must not shadow the CPU prompt length."""
    prompt_len, frames, q = 4, 10, 31
    codes = torch.arange(frames * q, dtype=torch.long).reshape(frames, q) % 1024
    request = SimpleNamespace(
        additional_information={"unrelated": "value"},
        additional_information_cpu={
            "codes": {"audio": codes},
            "nvc_logical_prompt_len": prompt_len,
        },
    )
    payload = talker2code2wav_full_payload(request=request, is_finished=True)
    assert payload.codes.audio.shape == (frames - (prompt_len - 1), q)
    assert torch.equal(payload.codes.audio, codes[prompt_len - 1 :])


def test_full_payload_reads_prompt_len_from_multimodal_output_meta() -> None:
    """The runner passes the production talker wake via multimodal_output."""
    prompt_len, frames, q = 4, 10, 31
    codes = torch.arange(frames * q, dtype=torch.long).reshape(frames, q) % 1024
    payload = talker2code2wav_full_payload(
        request=SimpleNamespace(additional_information=None, additional_information_cpu=None),
        multimodal_output={
            "codes": {"audio": codes},
            "meta": {"nvc_logical_prompt_len": torch.tensor([prompt_len], dtype=torch.long)},
        },
        is_finished=True,
    )
    assert payload.codes.audio.shape == (frames - (prompt_len - 1), q)
    assert torch.equal(payload.codes.audio, codes[prompt_len - 1 :])


def test_full_payload_reads_prompt_len_from_intermediate_buffer() -> None:
    """model_intermediate_buffer is the last request-info source consulted."""
    prompt_len, frames, q = 4, 10, 31
    codes = torch.arange(frames * q, dtype=torch.long).reshape(frames, q) % 1024
    request = SimpleNamespace(
        additional_information=None,
        additional_information_cpu=None,
        model_intermediate_buffer={"meta": {"nvc_logical_prompt_len": prompt_len}},
    )
    payload = talker2code2wav_full_payload(
        request=request,
        multimodal_output={"codes.audio": codes},
        is_finished=True,
    )
    assert payload.codes.audio.shape == (frames - (prompt_len - 1), q)
    assert torch.equal(payload.codes.audio, codes[prompt_len - 1 :])


def test_full_payload_decodes_serialized_prompt_len() -> None:
    """The offline transport can deliver request info as a serialized payload."""
    from vllm_omni.engine import AdditionalInformationEntry, AdditionalInformationPayload

    prompt_len, frames, q = 4, 10, 31
    codes = torch.arange(frames * q, dtype=torch.long).reshape(frames, q) % 1024
    request = SimpleNamespace(
        additional_information=AdditionalInformationPayload(
            entries={"meta.nvc_logical_prompt_len": AdditionalInformationEntry(scalar_data=prompt_len)}
        ),
        additional_information_cpu=None,
    )
    payload = talker2code2wav_full_payload(
        request=request,
        multimodal_output={"codes.audio": codes},
        is_finished=True,
    )
    assert payload.codes.audio.shape == (frames - (prompt_len - 1), q)
    assert torch.equal(payload.codes.audio, codes[prompt_len - 1 :])


def test_full_payload_missing_prompt_len_fails_explicitly() -> None:
    codes = torch.zeros((5, 31), dtype=torch.long)
    request = SimpleNamespace(
        additional_information={"codes": {"audio": codes}},
        additional_information_cpu=None,
    )
    with pytest.raises(ValueError, match="nvc_logical_prompt_len"):
        talker2code2wav_full_payload(request=request, is_finished=True)


def test_code2wav_distinguishes_empty_payload_from_missing_info() -> None:
    from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_code2wav import (
        NemotronVoiceChatCode2Wav,
    )

    extract = NemotronVoiceChatCode2Wav._codes_from_runtime_info
    # Explicit empty payload (e.g. zero frames after the prompt trim): the
    # empty tensor comes back as-is -> empty audio, never a placeholder-id
    # decode.
    empty = extract(None, {"codes": {"audio": torch.empty(0, dtype=torch.long)}})
    assert isinstance(empty, torch.Tensor) and empty.numel() == 0
    # Missing codes info entirely -> None (forward raises: placeholder
    # input_ids are never decoded).
    assert extract(None, {"meta": {}}) is None
    assert extract(None, None) is None
    # Normal payload passes through (nested and flattened key forms).
    codes = torch.zeros((3, 31), dtype=torch.long)
    assert extract(None, {"codes": {"audio": codes}}) is codes
    assert extract(None, {"codes.audio": codes}) is codes


def test_validate_code_stack_negatives() -> None:
    from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_code2wav import (
        validate_code_stack,
    )

    good = torch.zeros((4, 31), dtype=torch.long)
    assert validate_code_stack(good, 31, 1024).shape == (4, 31)
    with pytest.raises(ValueError, match="not divisible"):
        validate_code_stack(torch.zeros(100, dtype=torch.long), 31, 1024)
    with pytest.raises(ValueError, match="shaped"):
        validate_code_stack(torch.zeros((4, 30), dtype=torch.long), 31, 1024)
    bad = good.clone()
    bad[1, 5] = 1024
    with pytest.raises(ValueError, match="out-of-range"):
        validate_code_stack(bad, 31, 1024)


def test_scalar_bool_normalizes_tensor_metadata() -> None:
    from vllm_omni.model_executor.models.nemotron_voicechat.runtime_info import scalar_bool

    assert scalar_bool(True)
    assert scalar_bool(torch.tensor(True))
    assert scalar_bool(torch.tensor([True]))
    assert not scalar_bool(torch.empty(0, dtype=torch.bool))
    with pytest.raises(ValueError, match="scalar boolean metadata"):
        scalar_bool(torch.tensor([True, False]))


def _bare_code2wav(use_codec_cache: bool):
    from torch import nn

    from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_code2wav import (
        NemotronVoiceChatCode2Wav,
    )

    class _FakeCodec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))
            self.calls: list[tuple[int, bool]] = []

        def decode(self, codes, lens, cache=None, flush=False):
            frames = int(codes.shape[1])
            self.calls.append((frames, cache is not None))
            wav = torch.zeros(1, 1, frames * 4, dtype=torch.float32)
            return wav, lens * 4

    model = NemotronVoiceChatCode2Wav.__new__(NemotronVoiceChatCode2Wav)
    nn.Module.__init__(model)
    model._num_quantizers = 31
    model._codebook_size = 1024
    model._sample_rate = 22050
    model._wav_per_frame = 4
    model._use_codec_cache = use_codec_cache
    model.requires_request_ids = use_codec_cache
    model._stream_caches = {}
    model.audio_codec = _FakeCodec()
    return model


def test_code2wav_incremental_cache_decodes_only_new_frames() -> None:
    model = _bare_code2wav(use_codec_cache=True)
    q = 31

    def chunk_info(frames: int, left: int) -> dict:
        return {
            "codes": {"audio": torch.zeros((frames, q), dtype=torch.long)},
            "meta": {"left_context_size": left},
        }

    # Chunk 0: 13 cumulative frames, none emitted yet -> decode 13 with a cache.
    out = model.forward(runtime_additional_information=[chunk_info(13, 0)], request_ids=["r0"])
    assert model.audio_codec.calls == [(13, True)]
    assert out.multimodal_outputs["model_outputs"][0].numel() == 13 * 4
    assert "r0" in model._stream_caches
    # Chunk 1: 20 cumulative, 13 emitted -> decode only the 7 NEW frames, same cache.
    cache = model._stream_caches["r0"]
    out = model.forward(runtime_additional_information=[chunk_info(20, 13)], request_ids=["r0"])
    assert model.audio_codec.calls[-1] == (7, True)
    assert model._stream_caches["r0"] is cache
    assert out.multimodal_outputs["model_outputs"][0].numel() == 7 * 4
    # Request end drops the per-request cache.
    model.on_requests_finished(["r0"])
    assert "r0" not in model._stream_caches


def test_code2wav_prefix_redecode_unchanged_without_cache_flag() -> None:
    model = _bare_code2wav(use_codec_cache=False)
    q = 31
    info = {
        "codes": {"audio": torch.zeros((20, q), dtype=torch.long)},
        "meta": {"left_context_size": 13},
    }
    out = model.forward(runtime_additional_information=[info], request_ids=["r0"])
    # Full cumulative decode (no cache), then slice off the emitted prefix.
    assert model.audio_codec.calls == [(20, False)]
    assert out.multimodal_outputs["model_outputs"][0].numel() == (20 - 13) * 4


def test_tokenizer_resolution_failure_is_actionable(monkeypatch) -> None:
    from transformers import AutoConfig

    from vllm_omni.model_executor.models.nemotron_voicechat.configuration_nemotron_voicechat import (
        NemotronVoiceChatConfig,
    )

    def _boom(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(AutoConfig, "from_pretrained", _boom)
    with pytest.raises(RuntimeError, match="NEMOTRON_VOICECHAT_LLM_PATH"):
        NemotronVoiceChatConfig(
            data={"frame_length": 0.08, "source_sample_rate": 16000, "target_sample_rate": 22050},
            model={
                "inference_speaker_name": "Aria",
                "stt": {"model": {"perception": {"encoder": {}}, "pretrained_llm": "nvidia/nope"}},
                "speech_generation": {"model": {"tts_config": {}, "codec_config": {}}},
            },
        )


def test_sanitize_tts_model_cfg_disables_pretrained_loads(monkeypatch) -> None:
    from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_talker import (
        sanitize_tts_model_cfg,
    )

    original: dict[str, Any] = {
        "pretrained_lm_name": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "pretrained_codec_model": "/some/external/codec.ckpt",
        "tts_config": {
            "pretrained_text_name": "some/hub-llm",
            "backbone_type": "gemma3_text",
            "cas_config": {"pretrained_tokenizer_name": "some/hub-tokenizer", "keep": 1},
        },
    }
    monkeypatch.delenv("NEMOTRON_VOICECHAT_LLM_PATH", raising=False)
    cfg = sanitize_tts_model_cfg(original)
    # External weight-load triggers are gone; construction is config-only.
    assert "pretrained_text_name" not in cfg["tts_config"]
    assert "pretrained_codec_model" not in cfg
    assert "pretrained_tokenizer_name" not in cfg["tts_config"]["cas_config"]
    assert cfg["tts_config"]["cas_config"]["keep"] == 1
    # Tokenizer reference survives.
    assert cfg["pretrained_lm_name"] == "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
    # The shared stage config is never mutated (deep copy).
    assert original["tts_config"]["pretrained_text_name"] == "some/hub-llm"

    # Air-gapped override reroutes the tokenizer reference.
    monkeypatch.setenv("NEMOTRON_VOICECHAT_LLM_PATH", "/local/nemotron")
    cfg = sanitize_tts_model_cfg(original)
    assert cfg["pretrained_lm_name"] == "/local/nemotron"


def test_code2wav_token_only_sizes_placeholder() -> None:
    talker_output = SimpleNamespace(
        finished=True,
        outputs=[SimpleNamespace(token_ids=[0] * 9, cumulative_token_ids=None)],
    )
    inputs = talker2code2wav_token_only([talker_output])
    assert len(inputs) == 1
    assert len(inputs[0]["prompt_token_ids"]) == 9


# =========================
# Async-chunk (streaming) producers
# =========================


def _fake_transfer_manager(codec_chunk_frames: int | None = None, *, native_talker: bool = False):
    extra: dict[str, object] = {}
    if codec_chunk_frames is not None:
        extra["codec_chunk_frames"] = codec_chunk_frames
    if native_talker:
        extra["native_talker"] = True
    return SimpleNamespace(
        request_payload={},
        connector=SimpleNamespace(config={"extra": extra}),
        put_req_chunk={},
    )


def _streaming_request(prompt_len: int, generated: list[int], info: dict | None = None):
    return SimpleNamespace(
        external_req_id="req-0",
        prompt_token_ids=list(range(100, 100 + prompt_len)) + [_PAD],
        output_token_ids=generated,
        additional_information=info,
    )


def test_thinker2talker_async_chunk_cumulative_timeline() -> None:
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        thinker2talker_async_chunk,
    )

    tm = _fake_transfer_manager()
    req = _streaming_request(prompt_len=3, generated=[7])
    payload = thinker2talker_async_chunk(tm, {}, req, is_finished=False)
    assert payload is not None
    assert payload.ids.all == [_PAD] * 3 + [7]
    assert payload.meta.num_processed_tokens == 3
    assert payload.meta.next_stage_prompt_len == 1
    assert not bool(payload.meta.finished)

    # No new tokens since the last chunk -> skip.
    assert thinker2talker_async_chunk(tm, {}, req, is_finished=False) is None

    # More tokens -> longer cumulative timeline; final chunk sets finished.
    req.output_token_ids = [7, 8, 9]
    payload = thinker2talker_async_chunk(tm, {}, req, is_finished=True)
    assert payload.ids.all == [_PAD] * 3 + [7, 8, 9]
    assert payload.meta.next_stage_prompt_len == 1
    assert bool(payload.meta.finished)


def test_thinker2talker_duplex_native_talker_preserves_prewarmed_prompt_length() -> None:
    """Duplex native talker must keep its prewarmed speaker-prompt length on MRv2.

    Regression test for #12831: emitting ``meta.next_stage_prompt_len=1`` on
    duplex native-talker chunks caused ``OmniSchedulingCoordinator`` to shrink
    the prewarmed ``async_chunk_prewarm_prompt_len`` (e.g. 37) placeholders to
    1 before step 0, dripping the speaker-prompt prefill one position per 80 ms
    frame.
    """
    from vllm import SamplingParams

    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
    from vllm_omni.data_entry_keys import to_dict
    from vllm_omni.distributed.omni_connectors.adapter import construct_next_stage_streaming_input_prompt
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        thinker2talker_async_chunk,
    )
    from vllm_omni.request import OmniRequest
    from vllm_omni.worker.scheduling_metadata_adapter import DefaultSchedulingMetadataAdapter

    tm = _fake_transfer_manager(native_talker=True)
    duplex_info = {"duplex": {"data_plane": True}}
    thinker_req = _streaming_request(prompt_len=10, generated=[], info=duplex_info)

    # Stage 1 prewarmed request with talker_init_len == 37 placeholder tokens.
    talker_init_len = 37
    talker_req = OmniRequest(
        "req-0",
        [0] * talker_init_len,
        SamplingParams(max_tokens=16383, stop_token_ids=[1]),
        pooling_params=None,
        external_req_id="req-0",
        resumable=True,
    )
    adapter = DefaultSchedulingMetadataAdapter()
    coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)

    # Chunk 0: first duplex frame. next_stage_prompt_len is omitted so MRv2
    # keeps all 37 prewarmed placeholders for a single speaker-prompt prefill.
    chunk0 = thinker2talker_async_chunk(tm, {}, thinker_req, is_finished=False, new_token_ids=[7])
    assert chunk0 is not None
    assert chunk0.ids.all == [_PAD, 7]
    assert chunk0.ids.prompt == [0]
    assert chunk0.meta.next_stage_prompt_len is None
    assert chunk0.meta.codec_streaming is True
    assert not bool(chunk0.meta.finished)

    wire0 = to_dict(chunk0)
    assert "next_stage_prompt_len" not in wire0["meta"]
    assert adapter.extract(wire0, model_mode="ar") is None

    # Even when duplex_perf_chunk rides along, resize_prompt_to stays None and
    # the 37 prewarmed placeholders survive intact.
    wire0_with_perf = {**wire0, "meta": {**wire0["meta"], "duplex_perf_chunk": [0, 1]}}
    update0 = adapter.extract(wire0_with_perf, model_mode="ar")
    assert update0 is not None
    assert update0.resize_prompt_to is None
    coordinator.update_request_metadata({"req-0": talker_req}, {"req-0": update0})
    assert talker_req.num_prompt_tokens == talker_init_len
    assert len(talker_req.prompt_token_ids) == talker_init_len

    # Chunk 1 arriving before step 0 completes (coalesced chunks or mid-chunked
    # prefill where _output_token_ids is still empty) must also preserve the
    # prewarmed length and any already-computed prefill progress.
    talker_req.num_computed_tokens = 20
    chunk1 = thinker2talker_async_chunk(tm, {}, thinker_req, is_finished=False, new_token_ids=[8])
    assert chunk1 is not None
    assert chunk1.ids.all == [_PAD, 7, 8]
    assert chunk1.meta.next_stage_prompt_len is None
    wire1 = to_dict(chunk1)
    assert adapter.extract(wire1, model_mode="ar") is None
    assert talker_req.num_prompt_tokens == talker_init_len
    assert talker_req.num_computed_tokens == 20

    # Legacy chunk-transfer adapter fallback still extends by 1 placeholder per
    # subsequent chunk via ids.prompt=[0].
    talker_req.num_computed_tokens = talker_init_len
    replaced = construct_next_stage_streaming_input_prompt(wire1, talker_req)
    assert replaced is False
    assert talker_req.num_prompt_tokens == talker_init_len + 1
    assert len(talker_req.prompt_token_ids) == talker_init_len + 1

    # Burst of two thinker tokens still drips one new position per chunk with
    # next_stage_prompt_len omitted on both chunks.
    chunk2 = thinker2talker_async_chunk(tm, {}, thinker_req, is_finished=False, new_token_ids=[9, 10])
    chunk3 = thinker2talker_async_chunk(tm, {}, thinker_req, is_finished=False, new_token_ids=[])
    assert chunk2 is not None and chunk2.ids.all == [_PAD, 7, 8, 9]
    assert chunk3 is not None and chunk3.ids.all == [_PAD, 7, 8, 9, 10]
    assert chunk2.meta.next_stage_prompt_len is None
    assert chunk3.meta.next_stage_prompt_len is None


def test_thinker2talker_duplex_vendored_talker_resizes_to_single_placeholder() -> None:
    """The vendored duplex talker (native_talker=False) keeps its 1-token prompt resize."""
    from vllm import SamplingParams

    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
    from vllm_omni.data_entry_keys import to_dict
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        thinker2talker_async_chunk,
    )
    from vllm_omni.outputs import SchedulingMetadataUpdate
    from vllm_omni.request import OmniRequest
    from vllm_omni.worker.scheduling_metadata_adapter import DefaultSchedulingMetadataAdapter

    tm = _fake_transfer_manager(native_talker=False)
    thinker_req = _streaming_request(prompt_len=10, generated=[], info={"duplex": {"data_plane": True}})
    chunk0 = thinker2talker_async_chunk(tm, {}, thinker_req, is_finished=False, new_token_ids=[7])
    assert chunk0 is not None
    assert chunk0.meta.next_stage_prompt_len == 1

    update = DefaultSchedulingMetadataAdapter().extract(to_dict(chunk0), model_mode="ar")
    assert update == SchedulingMetadataUpdate(resize_prompt_to=1)

    talker_req = OmniRequest(
        "req-0",
        [0] * 12,
        SamplingParams(max_tokens=16383, stop_token_ids=[1]),
        pooling_params=None,
        external_req_id="req-0",
        resumable=True,
    )
    coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
    coordinator.update_request_metadata({"req-0": talker_req}, {"req-0": update})
    assert talker_req.num_prompt_tokens == 1
    assert talker_req.prompt_token_ids == [0]


def test_talker2code2wav_async_chunk_cadence_and_left_context() -> None:
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        talker2code2wav_async_chunk,
    )

    tm = _fake_transfer_manager(codec_chunk_frames=2)
    prompt_len = 3
    info = {"nvc_logical_prompt_len": prompt_len}
    req = _streaming_request(prompt_len=prompt_len, generated=[], info=info)

    def cumulative(rows: int) -> dict:
        # Talker rows are timeline steps t=1..; prompt region occupies the
        # first prompt_len-1 rows before acoustic frames start.
        return {"codes": {"audio": torch.arange((prompt_len - 1 + rows) * 31).reshape(-1, 31)}}

    # Only prompt-region rows so far -> nothing to ship.
    assert talker2code2wav_async_chunk(tm, cumulative(0), req, is_finished=False) is None
    # One new frame < chunk size 2 -> hold.
    assert talker2code2wav_async_chunk(tm, cumulative(1), req, is_finished=False) is None
    # Two frames -> first chunk, no left context.
    payload = talker2code2wav_async_chunk(tm, cumulative(2), req, is_finished=False)
    assert payload is not None
    assert payload.meta.left_context_size == 0
    assert payload.codes.audio.shape == (2, 31)
    # Third frame + finished -> cumulative history with left context 2.
    payload = talker2code2wav_async_chunk(tm, cumulative(3), req, is_finished=True)
    assert payload.meta.left_context_size == 2
    assert payload.codes.audio.shape == (3, 31)
    assert bool(payload.meta.finished)


def test_talker2code2wav_async_chunk_requires_prompt_len() -> None:
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        talker2code2wav_async_chunk,
    )

    tm = _fake_transfer_manager()
    req = _streaming_request(prompt_len=3, generated=[], info=None)
    with pytest.raises(ValueError, match="logical prompt length"):
        talker2code2wav_async_chunk(tm, {"codes": {"audio": torch.zeros(5, 31, dtype=torch.long)}}, req)


def test_talker2code2wav_duplex_keeps_cumulative_history_across_wakes() -> None:
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        talker2code2wav_async_chunk,
    )

    tm = _fake_transfer_manager(codec_chunk_frames=2)
    prompt_len = 3
    req = _streaming_request(
        prompt_len=prompt_len,
        generated=[],
        info={"meta": {"codec_streaming": torch.tensor([True])}, "nvc_logical_prompt_len": prompt_len},
    )
    prompt_rows = torch.zeros((prompt_len - 1, 31), dtype=torch.long)
    first = torch.full((1, 31), 101, dtype=torch.long)
    second = torch.full((1, 31), 202, dtype=torch.long)

    for rows, finished in ((prompt_rows, False), (torch.cat([prompt_rows, first]), False)):
        payload = talker2code2wav_async_chunk(
            tm,
            {"codes": {"audio": rows}, "meta": {"codec_streaming": torch.tensor([True])}},
            req,
            is_finished=finished,
        )
        assert payload is not None and not bool(payload.meta.finished)

    payload = talker2code2wav_async_chunk(
        tm,
        {
            "codes": {"audio": torch.cat([prompt_rows, first, second])},
            "meta": {"codec_streaming": torch.tensor([True])},
        },
        req,
        is_finished=True,
    )

    assert payload is not None
    assert not bool(payload.meta.finished)
    assert not bool(payload.meta.is_segment_finished)
    assert torch.equal(payload.codes.audio, torch.cat([first, second]))
    assert tm.request_payload["req-0"]["nvc_frames_seen"] == 2


class _FakeTTSModelOutput:
    past_key_values = None


class _FakeTTS:
    """Stub DuplexEARTTS: infer_codes_one_step returns a constant code row."""

    def __init__(self, q: int = 31):
        self.q = q
        self.steps = 0

    def set_init_inputs(self, speaker_name: str) -> None:
        del speaker_name

    def get_init_inputs(self, B: int) -> dict:  # noqa: N803 — mirrors the vendored DuplexEARTTS signature
        return {
            "code": torch.zeros((B, 2, self.q), dtype=torch.long),
            "subword_ids": torch.zeros((B, 3), dtype=torch.long),
        }

    def _get_generation_config(self, guidance_enabled: bool):
        del guidance_enabled
        return {}

    def tts_model(self, **kwargs):
        del kwargs
        return _FakeTTSModelOutput()

    def infer_codes_one_step(self, **kwargs):
        del kwargs
        self.steps += 1
        return torch.full((1, 1, self.q), self.steps, dtype=torch.long), None


def _bare_talker():
    from torch import nn

    from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_talker import (
        NemotronVoiceChatTalkerForConditionalGeneration,
    )

    talker = NemotronVoiceChatTalkerForConditionalGeneration.__new__(NemotronVoiceChatTalkerForConditionalGeneration)
    nn.Module.__init__(talker)
    talker.tts = _FakeTTS()
    talker._sessions = {}
    talker._hidden = 8
    talker._dtype = torch.float32
    talker._speaker_name = "Aria"
    talker._step_graph = None
    talker._use_native_backbone = False
    talker.config = SimpleNamespace(tts_cfg={"inference_guidance_enabled": False})
    return talker


def _async_info(
    timeline: list[int],
    prompt_len: int,
    finished: bool,
    request_id: str = "req-0",
    *,
    codec_streaming: bool = False,
) -> dict:
    return {
        "request_id": request_id,
        "additional_information": {
            "ids": {"all": list(timeline)},
            "meta": {
                "num_processed_tokens": prompt_len,
                "finished": torch.tensor(finished),
                "request_id": request_id,
                "codec_streaming": codec_streaming,
            },
        },
    }


def test_talker_output_keeps_streaming_codec_mode_on_wire() -> None:
    talker = _bare_talker()
    output = talker.make_omni_output(
        torch.zeros((1, talker._hidden)),
        model_intermediate_buffer=[
            {
                "codes": {"audio": torch.zeros((1, 31), dtype=torch.long)},
                "meta": {
                    "nvc_logical_prompt_len": 3,
                    "codec_streaming": torch.tensor(True),
                    "request_id": "req-duplex",
                },
            }
        ],
    )

    meta = output.multimodal_outputs["meta"]
    assert meta["nvc_logical_prompt_len"].item() == 3
    assert meta["codec_streaming"].item() is True


def test_code2wav_accepts_tensor_streaming_flag() -> None:
    from torch import nn

    from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_code2wav import (
        NemotronVoiceChatCode2Wav,
    )

    class _FakeCodec(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self.cache = None

        def decode(self, codes, lens, cache=None):
            del codes, lens
            self.cache = cache
            return torch.zeros((1, 4)), torch.tensor([4])

    model = NemotronVoiceChatCode2Wav.__new__(NemotronVoiceChatCode2Wav)
    nn.Module.__init__(model)
    model._sample_rate = 22050
    model._num_quantizers = 31
    model._codebook_size = 1024
    model._wav_per_frame = 1764
    model._use_codec_cache = False
    model._stream_caches = {}
    model.audio_codec = _FakeCodec()

    output = model.forward(
        runtime_additional_information=[
            {
                "codes": {"audio": torch.zeros((1, 31), dtype=torch.long)},
                "meta": {"codec_streaming": torch.tensor([True]), "request_id": "req-codec"},
            }
        ]
    )

    assert "req-codec" in model._stream_caches
    assert model.audio_codec.cache is model._stream_caches["req-codec"]
    assert output.multimodal_outputs["model_outputs"][0].shape == (4,)


def test_talker_duplex_drains_each_wake_and_keeps_cumulative_code_history() -> None:
    """P2: chunk 0's PAD prompt region must not cost one upstream chunk per step,
    and P1: a coalesced chunk (2+ new positions, 1 wake) must be fully drained."""
    talker = _bare_talker()
    pad, prompt_len = 12, 4
    ids = torch.zeros(1, dtype=torch.long)

    # Prefill wake: chunk 0 carries only the PAD prompt region.
    info = _async_info([pad] * prompt_len, prompt_len, finished=False)
    info["additional_information"]["meta"]["codec_streaming"] = torch.tensor([True])
    talker.preprocess(ids, None, _omni_is_prefill=True, **info)
    session = talker._sessions["req-0"]
    assert session["step"] == 1 and not session["sync_mode"]

    # First decode wake: drains ALL prompt-region steps (t=1..P-1) at once.
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info)
    assert session["step"] == prompt_len  # t advanced 1 -> P in one wake
    assert update["codes"]["audio"].shape == (prompt_len - 1, 31)
    assert float(embeds[0, 0]) == 1.0  # current scheduler segment is drained

    # Coalesced chunk: TWO new frame tokens arrive in ONE wake (delayed save
    # thread merged two thinker steps). Both must be consumed by this wake.
    info2 = _async_info([pad] * prompt_len + [7, 8], prompt_len, finished=False)
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info2)
    assert session["step"] == prompt_len + 2
    assert update["codes"]["audio"].shape == (prompt_len + 1, 31)
    assert float(embeds[0, 0]) == 1.0

    # Zero-progress wake: never fabricate frames. The stop flag parks this
    # resumable scheduler request until another connector chunk arrives.
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info2)
    assert session["step"] == prompt_len + 2
    assert update == {}
    assert float(embeds[0, 0]) == 1.0

    # Final chunk: one more token + finished marker -> drain + stop flag.
    info3 = _async_info([pad] * prompt_len + [7, 8, 9], prompt_len, finished=True)
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info3)
    assert session["step"] == prompt_len + 3
    assert update["codes"]["audio"].shape == (prompt_len + 2, 31)
    assert float(embeds[0, 0]) == 1.0  # stop


def test_talker_drains_all_received_positions_per_wake() -> None:
    """P2: chunk 0's PAD prompt region must not cost one upstream chunk per step,
    and P1: a coalesced chunk (2+ new positions, 1 wake) must be fully drained."""
    talker = _bare_talker()
    pad, prompt_len = 12, 4
    ids = torch.zeros(1, dtype=torch.long)

    # Prefill wake: chunk 0 carries only the PAD prompt region.
    info = _async_info([pad] * prompt_len, prompt_len, finished=False)
    talker.preprocess(ids, None, _omni_is_prefill=True, **info)
    session = talker._sessions["req-0"]
    assert session["step"] == 1 and not session["sync_mode"]

    # First resumed wake: drains ALL prompt-region steps (t=1..P-1) at once.
    # vLLM 0.28 reports each resumed one-token segment as prefill; the model
    # session must still advance instead of restarting its EAR-TTS warmup.
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=True, **info)
    assert session["step"] == prompt_len  # t advanced 1 -> P in one wake
    assert update["codes"]["audio"].shape == (prompt_len - 1, 31)
    assert float(embeds[0, 0]) == 0.0  # offline stream waits for upstream terminal

    # Coalesced chunk: TWO new frame tokens arrive in ONE wake (delayed save
    # thread merged two thinker steps). Both must be consumed by this wake.
    info2 = _async_info([pad] * prompt_len + [7, 8], prompt_len, finished=False)
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info2)
    assert session["step"] == prompt_len + 2
    assert update["codes"]["audio"].shape == (prompt_len + 1, 31)
    assert float(embeds[0, 0]) == 0.0

    # Zero-progress wake: never fabricate frames or end the offline stream
    # before the thinker sends its terminal marker.
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info2)
    assert session["step"] == prompt_len + 2
    assert update == {}
    assert float(embeds[0, 0]) == 0.0

    info3 = _async_info([pad] * prompt_len + [7, 8, 9], prompt_len, finished=True)
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info3)
    assert session["step"] == prompt_len + 3
    assert update["codes"]["audio"].shape == (prompt_len + 2, 31)
    assert float(embeds[0, 0]) == 1.0  # stop


def test_talker_native_codec_stream_ends_each_received_segment() -> None:
    talker = _bare_talker()
    ids = torch.zeros(1, dtype=torch.long)
    info = _async_info([12, 12, 7], 2, finished=False, codec_streaming=True)
    talker.preprocess(ids, None, _omni_is_prefill=True, **info)

    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info)

    assert update["codes"]["audio"].shape == (2, 31)
    assert float(embeds[0, 0]) == 1.0


def test_talker_sync_mode_drains_whole_timeline_in_one_wake() -> None:
    """Sync mode ships the whole timeline up front: the first decode wake runs
    every TTS step back-to-back (no per-frame engine round trip) and emits the
    stop flag with the full cumulative code stack."""
    talker = _bare_talker()
    pad, prompt_len = 12, 3
    ids = torch.zeros(1, dtype=torch.long)
    info = {
        "request_id": "req-1",
        "additional_information": {
            "nvc_text_timeline": [pad] * prompt_len + [7, 8],
            "nvc_logical_prompt_len": prompt_len,
        },
    }
    talker.preprocess(ids, None, _omni_is_prefill=True, **info)
    session = talker._sessions["req-1"]
    assert session["sync_mode"] and session["upstream_finished"]
    _, embeds, update = talker.preprocess(ids, None, _omni_is_prefill=False, **info)
    assert session["step"] == 5  # t advanced 1 -> T in one wake
    assert update["codes"]["audio"].shape == (4, 31)
    assert float(embeds[0, 0]) == 1.0  # stop flag on the same wake


def test_ack_end_only_changes_talker_boundary() -> None:
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import thinker2talker_async_chunk

    tm = _fake_transfer_manager()
    req = _streaming_request(3, [], {"duplex": {"data_plane": True}})
    for token, eos, expected in [(7, None, [7]), (_PAD, 2, [7, 2]), (_PAD, None, [7, 2, _PAD])]:
        req.output_token_ids.append(token)
        mm = {} if eos is None else {"nvc_ack_talker_eos": torch.tensor([eos])}
        payload = thinker2talker_async_chunk(tm, mm, req, new_token_ids=[token])
        assert payload.ids.all == [_PAD, *expected]
    assert req.output_token_ids == [7, _PAD, _PAD]
