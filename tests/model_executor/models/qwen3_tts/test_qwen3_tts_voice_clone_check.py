# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frontend rejection of unusable Qwen3-TTS Base requests (#3707, #3708)."""

import copy
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture
from vllm.sampling_params import SamplingParams
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from tests.model_executor.models.qwen3_tts.test_qwen3_tts_talker_preprocess import (
    _make_minimal_builder,
    _stub_text_embedding,
)
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine, StageRuntimeInfo
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.entrypoints.openai.tts_adapters.qwen3_tts import _ref_audio_wire_waveform
from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_FUSED_PIPELINE, QWEN3_TTS_PIPELINE
from vllm_omni.model_executor.models.qwen3_tts.prompt_checks import _overlay, check_tts_update, check_voice_clone_prompt
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_REF_CODE_KEY,
    PRECOMPUTED_REF_IDS_KEY,
    REF_AUDIO_CACHE_KEY,
    Qwen3TTSPromptEmbedsBuilder,
)
from vllm_omni.utils.speaker_cache import SpeakerEmbeddingCache
from vllm_omni.worker_v2.model_states.intermediate_buffer import OmniIntermediateBuffer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

NO_REF = "requires 'ref_audio' or 'speaker_embedding'"
NO_TEXT = "requires non-empty 'ref_text'"
NOT_INTACT = "does not reach the engine intact"
PROFILE = r"plain Qwen3-TTS streaming update \(without meta\.replace_streaming_prompt\) cannot set"
NO_INPUT_TEXT = "first item is non-blank"
REPLACE = {"meta": {"replace_streaming_prompt": True}}
AUDIO = ["ref.wav"]
TEXT = ["Reference words."]
SPK = [0.1] * 8
CODE = torch.zeros(4, 16, dtype=torch.long)
WAV = [0.0] * 1024  # The Talker's shortest usable reference waveform.
SHORT_WAV = [0.0] * 1023
EMPTY_WIRE = _ref_audio_wire_waveform(np.zeros(0, dtype=np.float32))
IDS = torch.arange(100, 112).reshape(1, 12)


def _prompt(**info):
    return {"prompt_token_ids": [0] * 4, "additional_information": {"text": ["Hi there."], **info}}


def _base(**info):
    return _prompt(task_type=["Base"], **info)


def _buffered(prompt, **buffer):
    return {**prompt, "model_intermediate_buffer": buffer}


VCP_SPK = [{"ref_spk_embedding": SPK}]
CACHED = {REF_AUDIO_CACHE_KEY: ["ref-artifacts"]}


@pytest.mark.parametrize(
    "prompt, error",
    [
        pytest.param(_base(), NO_REF, id="no-reference"),
        pytest.param(_base(ref_audio=[], ref_text=TEXT), NO_REF, id="empty-ref-audio"),
        pytest.param(_base(ref_audio=[None], ref_text=TEXT), NO_REF, id="none-ref-audio"),
        pytest.param(_base(ref_audio=["  "], ref_text=TEXT), NO_REF, id="blank-ref-audio"),
        pytest.param(_base(ref_audio="ref.wav", ref_text=TEXT), NO_REF, id="bare-string-ref-audio"),
        # An inline reference needs samples: the Talker raises on one without.
        pytest.param(_base(ref_audio=[[]], x_vector_only_mode=[True]), NO_REF, id="empty-waveform"),
        pytest.param(_base(ref_audio=[[[], 24000]], x_vector_only_mode=[True]), NO_REF, id="empty-waveform-with-sr"),
        pytest.param(
            _base(ref_audio=[[EMPTY_WIRE, 24000]], x_vector_only_mode=[True]), NO_REF, id="empty-wire-waveform"
        ),
        # ... nor one that is too short or has no sample rate.
        pytest.param(_base(ref_audio=[[SHORT_WAV, 24000]], x_vector_only_mode=[True]), NO_REF, id="short-waveform"),
        pytest.param(_base(ref_audio=[[WAV]], x_vector_only_mode=[True]), NO_REF, id="waveform-without-sample-rate"),
        pytest.param(_base(ref_audio=[[24000]], x_vector_only_mode=[True]), NO_REF, id="sample-rate-only"),
        # The Talker decodes only the first item.
        pytest.param(
            _base(ref_audio=[[], [WAV, 24000]], x_vector_only_mode=[True]), NO_REF, id="empty-waveform-before-usable"
        ),
        pytest.param(_base(x_vector_only_mode=[True]), NO_REF, id="xvec-no-reference"),
        pytest.param(
            _base(voice_clone_prompt=[{"ref_spk_embedding": SPK}], ref_text=TEXT), NO_REF, id="icl-embedding-only"
        ),
        pytest.param(
            _base(voice_clone_prompt=[{"ref_code": CODE.tolist()}], ref_text=TEXT), NO_REF, id="ref-code-only"
        ),
        pytest.param(
            # The Talker reads only a tensor/array ref_code from voice_clone_prompt.
            _base(voice_clone_prompt=[{"ref_code": CODE.tolist(), "ref_spk_embedding": SPK}], ref_text=TEXT),
            NO_REF,
            id="list-ref-code",
        ),
        pytest.param(_base(speaker=[""], ref_text=TEXT), NO_REF, id="blank-speaker"),
        # The engine core receives a tuple as a list, so the Talker runs this as Base.
        pytest.param(_prompt(task_type=("Base",)), NO_REF, id="tuple-base-task"),
        # The Talker takes the speaker embedding from ref_audio when the prompt has none.
        pytest.param(
            _base(codes={PRECOMPUTED_REF_CODE_KEY: CODE}, ref_text=TEXT), NO_REF, id="precomputed-ref-code-only"
        ),
        pytest.param(
            _base(codes={PRECOMPUTED_REF_CODE_KEY: torch.empty((0, 16))}, voice_clone_prompt=VCP_SPK, ref_text=TEXT),
            NO_REF,
            id="empty-precomputed-ref-code",
        ),
        pytest.param(
            _base(codes={PRECOMPUTED_REF_CODE_KEY: CODE.tolist()}, voice_clone_prompt=VCP_SPK, ref_text=TEXT),
            NO_REF,
            id="flat-list-precomputed-ref-code",
        ),
        pytest.param(_base(**{REF_AUDIO_CACHE_KEY: [""]}, ref_text=TEXT), NO_REF, id="empty-cache-key"),
        # The Talker's cached ref-audio artifacts hold no transcript.
        pytest.param(_base(**CACHED), NO_TEXT, id="cache-key-no-ref-text"),
        pytest.param(
            _base(codes={PRECOMPUTED_REF_CODE_KEY: CODE}, voice_clone_prompt=VCP_SPK),
            NO_TEXT,
            id="precomputed-ref-code-no-ref-text",
        ),
        # Model Runner V2 serves the request from the buffer laid over additional_information.
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), ref_audio=None), NO_REF, id="buffer-drops-ref-audio"
        ),
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), ref_text=["  "]), NO_TEXT, id="buffer-blanks-ref-text"
        ),
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, x_vector_only_mode=[True]), x_vector_only_mode=[False]),
            NO_TEXT,
            id="buffer-turns-off-xvec",
        ),
        # A plain streaming update replaces the buffer, so the reference must not live there alone.
        pytest.param(_buffered(_base(ref_text=TEXT), ref_audio=AUDIO), NO_REF, id="buffer-only-ref-audio"),
        # The buffer is checked as the Talker reads it too: a tuple task as Base, an empty waveform as no reference.
        pytest.param(_buffered(_prompt(), task_type=("Base",)), NO_REF, id="buffer-tuple-base-task"),
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), ref_audio=[[]]), NO_REF, id="buffer-empty-waveform"
        ),
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), ref_audio=[(np.zeros(1024, dtype=np.float32), 24000)]),
            NOT_INTACT,
            id="buffer-array-ref-audio",
        ),
        # The buffer travels as a plain dict: even a top-level tensor arrives as a raw buffer list.
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), codes={PRECOMPUTED_REF_CODE_KEY: CODE}),
            NOT_INTACT,
            id="buffer-tensor-ref-code",
        ),
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), ref_ids=IDS), NOT_INTACT, id="buffer-tensor-ref-ids"
        ),
        pytest.param(_base(ref_audio=AUDIO), NO_TEXT, id="no-ref-text"),
        pytest.param(_base(ref_audio=AUDIO, ref_text=[""]), NO_TEXT, id="empty-ref-text"),
        pytest.param(_base(ref_audio=AUDIO, ref_text=["  \t"]), NO_TEXT, id="blank-ref-text"),
        pytest.param(_base(ref_audio=AUDIO, x_vector_only_mode=[False]), NO_TEXT, id="explicit-icl"),
        # The Talker unwraps one list level, so flat ids fall back to x-vector mode.
        pytest.param(_base(ref_audio=AUDIO, ref_ids=[1, 2, 3]), NO_TEXT, id="flat-ref-ids"),
        # The Talker reads the transcript as ids[:, 3:-2] of one request.
        *(
            pytest.param(_base(ref_audio=AUDIO, **{key: ids}), NO_TEXT, id=f"{name}-{key}")
            for key in (PRECOMPUTED_REF_IDS_KEY, "ref_ids")
            for name, ids in (
                ("empty", torch.empty((1, 0), dtype=torch.long)),
                ("four-ids", IDS[:, :4]),
                ("two-requests", torch.arange(24).reshape(2, 12)),
            )
        ),
        # Only a top-level tensor survives the engine-core msgpack round trip; the rest arrive as raw buffers.
        *(
            pytest.param(_base(ref_audio=AUDIO, **{key: ids}), NOT_INTACT, id=f"{name}-{key}")
            for key in (PRECOMPUTED_REF_IDS_KEY, "ref_ids")
            for name, ids in (("str-array", np.array(["invalid"])), ("array", IDS.numpy()), ("listed-tensor", [IDS]))
        ),
        pytest.param(_base(ref_audio=AUDIO, voice_clone_prompt={"ref_ids": [IDS]}), NOT_INTACT, id="vcp-ref-ids"),
        pytest.param(_base(ref_audio=AUDIO, voice_clone_prompt={"ref_id": IDS}), NOT_INTACT, id="vcp-ref-id"),
        pytest.param(
            _base(voice_clone_prompt=[{"ref_code": CODE, "ref_spk_embedding": SPK, "ref_text": "Words."}]),
            NOT_INTACT,
            id="vcp-tensor-ref-code",
        ),
        pytest.param(
            _base(voice_clone_prompt=[{"ref_spk_embedding": torch.ones(8)}], x_vector_only_mode=[True]),
            NOT_INTACT,
            id="vcp-tensor-embedding",
        ),
        pytest.param(
            _base(ref_audio=[(np.zeros(16000, dtype=np.float32), 16000)], ref_text=TEXT),
            NOT_INTACT,
            id="array-ref-audio",
        ),
        # Even when too short to decode, an array gets the error that says how to send it.
        pytest.param(
            _base(ref_audio=[(np.zeros(16, dtype=np.float32), 16000)], ref_text=TEXT),
            NOT_INTACT,
            id="short-array-ref-audio",
        ),
        pytest.param(
            _base(codes={PRECOMPUTED_REF_CODE_KEY: CODE.numpy()}, voice_clone_prompt=VCP_SPK, ref_text=TEXT),
            NOT_INTACT,
            id="array-precomputed-ref-code",
        ),
        pytest.param(_base(ref_audio=AUDIO, speaker=["clone"]), NO_TEXT, id="issue-3708-shape"),
        pytest.param(
            _base(
                ref_audio=AUDIO,
                x_vector_only_mode=[True],
                voice_clone_prompt=[{"ref_spk_embedding": SPK, "icl_mode": True}],
            ),
            NO_TEXT,
            id="icl-mode-overrides-xvec",
        ),
        pytest.param([_base(ref_audio=AUDIO, ref_text=TEXT), _base()], NO_REF, id="one-bad-in-list"),
    ],
)
def test_rejects_unusable_base_request(prompt, error):
    with pytest.raises(ValueError, match=error):
        check_voice_clone_prompt(prompt, [])


_USABLE_BASE = [
    pytest.param(_base(ref_audio=AUDIO, ref_text=TEXT), id="icl-list-ref-text"),
    pytest.param(_base(ref_audio=AUDIO, ref_text="Reference words."), id="icl-scalar-ref-text"),
    pytest.param(_base(ref_audio=AUDIO, x_vector_only_mode=[True]), id="xvec-ref-audio"),
    pytest.param(_base(ref_audio=AUDIO, ref_ids=[list(range(100, 106))]), id="ref-ids"),
    pytest.param(_base(ref_audio=AUDIO, ref_ids=IDS), id="tensor-ref-ids"),
    pytest.param(_base(ref_audio=AUDIO, **{PRECOMPUTED_REF_IDS_KEY: IDS}), id="precomputed-ref-ids"),
    pytest.param(_base(ref_audio=AUDIO, voice_clone_prompt=[{"ref_ids": IDS.tolist()}]), id="vcp-ref-ids"),
    # Intentionally passed to the Talker: it resolves a stored voice from a cache this check cannot see.
    pytest.param(_base(speaker=["stored"]), id="stored-speaker-no-ref-left-to-talker"),
    pytest.param(_base(ref_audio=[[WAV, 24000]], ref_text=TEXT), id="plain-list-audio"),
    # Shapes the speech API's _build_tts_params sends.
    pytest.param(
        _base(ref_audio=[[_ref_audio_wire_waveform(np.asarray(WAV, dtype=np.float32)), 24000]], ref_text=TEXT),
        id="api-wire-audio",
    ),
    pytest.param(_base(voice_clone_prompt=[{"ref_spk_embedding": SPK}], x_vector_only_mode=[True]), id="api-embedding"),
    pytest.param(
        _base(speaker=["up"], voice_clone_prompt=[{"ref_spk_embedding": SPK}], x_vector_only_mode=[True]),
        id="api-uploaded-embedding",
    ),
    pytest.param(
        _base(speaker=["up"], ref_audio=["data:audio/wav;base64,AA"], ref_text=TEXT, x_vector_only_mode=[False]),
        id="api-uploaded-audio",
    ),
    pytest.param(_base(speaker=["pre"], x_vector_only_mode=[False], ref_text=TEXT), id="api-precomputed"),
    # Offline shapes the Talker serves without ref_audio.
    pytest.param(
        _base(codes={PRECOMPUTED_REF_CODE_KEY: CODE}, voice_clone_prompt=VCP_SPK, ref_text=TEXT),
        id="icl-precomputed-ref-code",
    ),
    pytest.param(
        # The Talker unwraps one list level, as it does for ref ids.
        _base(codes={PRECOMPUTED_REF_CODE_KEY: [CODE.tolist()]}, voice_clone_prompt=VCP_SPK, ref_text=TEXT),
        id="icl-list-precomputed-ref-code",
    ),
    pytest.param(_base(**CACHED, ref_text=TEXT), id="icl-cached-artifacts"),
    pytest.param(_base(**CACHED, x_vector_only_mode=[True]), id="xvec-cached-artifacts"),
    pytest.param(
        _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), ref_text=["Other words."], codes={"audio": CODE}),
        id="buffer-keeps-reference",
    ),
    # Both runners serve these as their merged task; a plain streaming update falls back to the info's.
    pytest.param(_buffered(_prompt(), task_type=["Base"], ref_audio=AUDIO, ref_text=TEXT), id="buffer-sets-base-task"),
    pytest.param(
        _buffered(
            _base(ref_audio=AUDIO, x_vector_only_mode=[True]),
            task_type=["CustomVoice"],
            speaker=["vivian"],
            x_vector_only_mode=[False],
        ),
        id="buffer-sets-custom-voice-task",
    ),
]
# Not Base, or not a request with additional_information: never checked.
_UNCHECKED = [
    pytest.param(_prompt(task_type=["CustomVoice"], speaker=["vivian"]), id="custom-voice"),
    pytest.param(_prompt(task_type=["VoiceDesign"], instruct=["calm"]), id="voice-design"),
    pytest.param(_prompt(ref_audio=AUDIO), id="no-task-type"),
    pytest.param({"prompt_token_ids": [0]}, id="streaming-close"),
    pytest.param("plain text", id="string"),
    pytest.param({"prompt_token_ids": [0, 0], "additional_information": {"text": ["more"]}}, id="text-chunk"),
]


@pytest.mark.parametrize("prompt", _USABLE_BASE + _UNCHECKED)
def test_passes_usable_or_unchecked_prompt(prompt):
    assert check_voice_clone_prompt(prompt, []) is prompt


def _ipc_request(info, buffer=None):
    # The engine-core path: serialize, pack, then the msgpack round trip of the core request.
    request = OmniEngineCoreRequest(
        request_id="r",
        prompt_token_ids=[0],
        mm_features=None,
        sampling_params=SamplingParams(),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        additional_information=serialize_additional_information(info),
        model_intermediate_buffer=buffer,
    )
    # v0.34 sends prompt token ids as a packed int32 ndarray (the decoder cannot
    # materialize a plain list into it); the real clients pack via
    # `_with_packed_prompt` in `add_request(_async)`.
    packed = _with_packed_prompt(request)
    return MsgpackDecoder(OmniEngineCoreRequest).decode(MsgpackEncoder().encode(packed))


def _ipc(info):
    return deserialize_additional_information(_ipc_request(info).additional_information)


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def _identical(a, b):
    # Same types all the way down (a tuple never equals a list), arrays and tensors compared by value.
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_identical, a, b))
    return a == b


@pytest.mark.parametrize("prompt", _USABLE_BASE)
def test_accepted_base_prompts_reach_the_engine_intact(prompt):
    info = prompt["additional_information"]
    received = _ipc(info)
    assert received.keys() == info.keys()
    for key, value in info.items():
        assert _same(value, received[key]), key
    check_voice_clone_prompt({**prompt, "additional_information": received}, [])
    ref_audio = received.get("ref_audio")
    if ref_audio is not None and not isinstance(ref_audio[0], str):
        # The Talker decodes an inline waveform without loading anything.
        object.__new__(Qwen3TTSPromptEmbedsBuilder).normalize_ref_audio(ref_audio[0])


def _mrv2_view(info, buffer):
    # The Talker's view after the real engine-core round trip and Model Runner V2's add_request.
    received = _ipc_request(info, buffer)
    mrv2 = OmniIntermediateBuffer(1)
    new_req = SimpleNamespace(
        req_id="r",
        prompt_embeds=None,
        additional_information=received.additional_information,
        model_intermediate_buffer=received.model_intermediate_buffer,
        mm_features=None,
        sampling_params=None,
    )
    mrv2.add_request(0, new_req)
    return received, {k: v for k, v in mrv2.buffers[0].items() if k != "req_id"}


def _passes(info):
    try:
        check_voice_clone_prompt({"additional_information": info}, [])
        return True
    except ValueError:
        return False


_BUFFERS = {
    "drops-ref-audio": {"ref_audio": None},
    "blanks-ref-text": {"ref_text": [""]},
    "new-ref-text": {"ref_text": ["Other words."]},
    "turns-off-xvec": {"x_vector_only_mode": [False]},
    "merges-codes": {"codes": {"audio": CODE.tolist()}},
    "replaces-vcp": {"voice_clone_prompt": {"icl_mode": True}},
    "tensor-ref-code": {"codes": {PRECOMPUTED_REF_CODE_KEY: CODE}},
    "tensor-ref-ids": {PRECOMPUTED_REF_IDS_KEY: IDS},
}


@pytest.mark.parametrize("buffer", list(_BUFFERS.values()), ids=list(_BUFFERS))
@pytest.mark.parametrize(
    "info",
    [
        {"ref_audio": AUDIO, "ref_text": TEXT},
        {"ref_audio": AUDIO, "x_vector_only_mode": [True]},
        {"voice_clone_prompt": VCP_SPK, "x_vector_only_mode": [True]},
        {"codes": {PRECOMPUTED_REF_CODE_KEY: CODE}, "voice_clone_prompt": VCP_SPK, "ref_text": TEXT},
    ],
    ids=["icl", "xvec", "xvec-embedding", "icl-precomputed-ref-code"],
)
def test_buffer_check_matches_the_mrv2_talker_view(info, buffer):
    # After the real engine-core round trip, Model Runner V2 builds the overlaid view, and the check
    # accepts a buffered request only when that view still passes.
    info = _base(**info)["additional_information"]
    check_voice_clone_prompt({"additional_information": info}, [])
    try:
        check_voice_clone_prompt({"additional_information": info, "model_intermediate_buffer": buffer}, [])
        accepted = True
    except ValueError:
        accepted = False
    received, talker_info = _mrv2_view(info, buffer)
    received_info = deserialize_additional_information(received.additional_information)
    assert _same(_overlay(received_info, received.model_intermediate_buffer), talker_info)
    served = _passes(talker_info)
    # A buffer tensor arrives as a raw buffer list, so the value the caller meant is lost even when
    # the view still has another reference: always rejected.
    values = [v for section in buffer.values() for v in (section.values() if isinstance(section, dict) else [section])]
    assert accepted == (served and not any(isinstance(v, torch.Tensor) for v in values))


@pytest.mark.parametrize("pipeline", [QWEN3_TTS_PIPELINE, QWEN3_TTS_FUSED_PIPELINE], ids=lambda p: p.model_type)
def test_pipelines_check_voice_clone_at_stage0(pipeline):
    hook = resolve_obj_by_qualname(pipeline.stages[0].prompt_transform_func)
    with pytest.raises(ValueError, match=NO_REF):
        hook(_base(), [])
    # The text check still runs first.
    with pytest.raises(ValueError, match="first item is non-blank"):
        hook(_base(text=["  "]), [])


@pytest.mark.parametrize(
    "prompt, message_type, error",
    [
        (_base(), "add_request", ValueError),
        (_base(ref_audio=AUDIO, ref_text=TEXT), "add_request", RuntimeError),
        ({"prompt_token_ids": [0]}, "streaming_update", RuntimeError),
        # Plain updates carry later chunks of a request already checked on submission.
        (_base(), "streaming_update", RuntimeError),
        # ... but still may not blank its text,
        (_buffered(_base(), text=["  "]), "streaming_update", ValueError),
        # and an update that replaces the prompt is checked like a new request.
        (_base(meta={"replace_streaming_prompt": True}), "streaming_update", ValueError),
        (_buffered(_base(), meta={"replace_streaming_prompt": True}), "streaming_update", ValueError),
        (
            _base(ref_audio=AUDIO, ref_text=TEXT, meta={"replace_streaming_prompt": True}),
            "streaming_update",
            RuntimeError,
        ),
        (_buffered(_base(), x_vector_only_mode=[True]), "streaming_update", (ValueError, PROFILE)),
    ],
    ids=[
        "invalid-request",
        "valid-request",
        "end-of-stream-update",
        "plain-update",
        "plain-update-blanks-text",
        "replace-update-without-reference",
        "buffer-replace-update-without-reference",
        "replace-update-with-reference",
        "plain-update-sets-reference-mode",
    ],
)
def test_engine_rejects_before_input_processing(mocker: MockerFixture, prompt, message_type, error):
    error, match = error if isinstance(error, tuple) else (error, None)
    engine = object.__new__(AsyncOmniEngine)
    params = SamplingParams(max_tokens=8)
    engine.default_sampling_params_list = [params]
    engine.stage_metadata = [StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")]
    engine.supported_tasks = ("speech",)
    engine.input_processor = mocker.Mock()
    engine.input_processor.process_inputs.side_effect = RuntimeError("reached")
    engine.prompt_transform_func = resolve_obj_by_qualname(QWEN3_TTS_PIPELINE.stages[0].prompt_transform_func)

    with pytest.raises(error, match=match):
        engine._build_add_request_message(
            request_id="req-1",
            prompt=prompt,
            sampling_params_list=[params],
            resumable=True,
            message_type=message_type,
        )
    assert engine.input_processor.process_inputs.called is (error is RuntimeError)


_FIRST_CHUNKS: dict[str, dict[str, Any]] = {
    "icl": {"ref_audio": AUDIO, "ref_text": TEXT},
    "xvec": {"ref_audio": AUDIO, "x_vector_only_mode": [True]},
    "xvec-embedding": {"voice_clone_prompt": VCP_SPK, "x_vector_only_mode": [True]},
    "icl-precomputed-ref-code": {
        "codes": {PRECOMPUTED_REF_CODE_KEY: CODE},
        "voice_clone_prompt": VCP_SPK,
        "ref_text": TEXT,
    },
    "icl-cached-artifacts": {**CACHED, "ref_text": TEXT},
    "icl-ref-ids": {"ref_audio": AUDIO, "ref_ids": [IDS.tolist()[0]]},
    "icl-precomputed-ref-ids": {"ref_audio": AUDIO, PRECOMPUTED_REF_IDS_KEY: IDS},
    "stored-speaker": {"speaker": ["stored"]},
}
_UPDATE_BUFFERS = {
    **_BUFFERS,
    "empty-ref-audio": {"ref_audio": []},
    "blank-ref-audio": {"ref_audio": ["  "]},
    "array-ref-audio": {"ref_audio": [np.zeros(1024, dtype=np.float32)]},
    "turns-off-xvec-with-ref-text": {"x_vector_only_mode": [False], "ref_text": TEXT},
    "resends-reference": {"ref_audio": AUDIO, "ref_text": TEXT},
    "turns-on-xvec": {"x_vector_only_mode": [True]},
    "drops-cached-artifacts": {REF_AUDIO_CACHE_KEY: None},
    "drops-ref-ids": {"ref_ids": None},
    "drops-precomputed-ref-ids": {PRECOMPUTED_REF_IDS_KEY: None},
    "drops-speaker": {"speaker": None},
    "empty-speaker": {"speaker": []},
    "blanks-speaker": {"speaker": [""]},
    "resends-embedding-reference": {"voice_clone_prompt": VCP_SPK, "x_vector_only_mode": [True]},
    "sets-voice-created-at": {"voice_created_at": [1]},
    "clears-voice-created-at": {"voice_created_at": None},
    "turns-off-xvec-with-reference": {"x_vector_only_mode": [False], "ref_audio": AUDIO, "ref_text": TEXT},
    "turns-on-xvec-with-ref-audio": {"x_vector_only_mode": [True], "ref_audio": AUDIO},
    "turns-on-xvec-with-waveform": {"x_vector_only_mode": [True], "ref_audio": [[WAV, 24000]]},
    "turns-on-xvec-with-wire-waveform": {
        "x_vector_only_mode": [True],
        "ref_audio": [[_ref_audio_wire_waveform(np.asarray(WAV, dtype=np.float32)), 24000]],
    },
    # A blank or empty reference is no reference, and the fields count when present, whatever their value.
    "turns-on-xvec-with-blank-ref-audio": {"x_vector_only_mode": [True], "ref_audio": [""]},
    "turns-on-xvec-with-empty-vcp": {"x_vector_only_mode": [True], "voice_clone_prompt": []},
    # An inline waveform without samples is no reference either: the Talker cannot decode it.
    "empty-waveform": {"ref_audio": [[]]},
    "turns-on-xvec-with-empty-waveform": {"x_vector_only_mode": [True], "ref_audio": [[]]},
    "turns-on-xvec-with-empty-wire-waveform": {"x_vector_only_mode": [True], "ref_audio": [[EMPTY_WIRE, 24000]]},
    "short-waveform": {"ref_audio": [[SHORT_WAV, 24000]]},
    "turns-on-xvec-with-short-waveform": {"x_vector_only_mode": [True], "ref_audio": [[SHORT_WAV, 24000]]},
    "turns-on-xvec-with-waveform-without-sample-rate": {"x_vector_only_mode": [True], "ref_audio": [[WAV]]},
    "turns-on-xvec-with-sample-rate-only": {"x_vector_only_mode": [True], "ref_audio": [[24000]]},
    # The Talker decodes only the first item.
    "turns-on-xvec-with-empty-waveform-before-usable": {"x_vector_only_mode": [True], "ref_audio": [[], [WAV, 24000]]},
    # The ref-audio cache key is not a reference the Talker can rebuild the profile from.
    "turns-on-xvec-with-cache-key": {**CACHED, "x_vector_only_mode": [True]},
    "clears-xvec": {"x_vector_only_mode": None},
    "sets-xvec-none": {"x_vector_only_mode": [None]},
    # A blank speaker is no stored voice, so the missing-reference check applies.
    "turns-on-xvec-blanks-speaker": {"speaker": [""], "x_vector_only_mode": [True]},
    # Sets a non-Base task, so it is not checked as a voice clone: the separate task_type gap.
    "turns-on-xvec-sets-custom-voice-task": {"task_type": ["CustomVoice"], "x_vector_only_mode": [True]},
    "turns-on-xvec-sets-base-task": {"task_type": ["Base"], "x_vector_only_mode": [True]},
    # The engine core receives a tuple as a list, so these run as Base.
    "tuple-base-task-sets-voice-created-at": {"task_type": ("Base",), "voice_created_at": [8]},
    "tuple-base-task-drops-ref-audio": {"task_type": ("Base",), "ref_audio": None},
    "tuple-base-task-turns-on-xvec-with-ref-audio": {
        "task_type": ("Base",),
        "x_vector_only_mode": [True],
        "ref_audio": AUDIO,
    },
    "tuple-ref-audio-turns-on-xvec": {"x_vector_only_mode": (True,), "ref_audio": ("ref.wav",)},
    "tuple-waveform-turns-on-xvec": {"x_vector_only_mode": [True], "ref_audio": [(WAV, 24000)]},
    "tuple-embedding-turns-on-xvec": {
        "x_vector_only_mode": [True],
        "voice_clone_prompt": [{"ref_spk_embedding": tuple(SPK)}],
    },
    "tuple-base-task-changes-speaker": {"task_type": ("Base",), "speaker": ("other",)},
    "sets-both-profile-keys": {"x_vector_only_mode": [True], "voice_created_at": [1]},
    # Another stored name can be a legitimate cache hit, so the Talker checks it, as on first submission.
    "changes-speaker": {"speaker": ["other"]},
    "next-text": {"text": ["Next words."]},
    # Needs the first chunk's task, which the caller cannot see: left to a follow-up.
    "only-sets-base-task": {"task_type": ["Base"]},
}
_UPDATE_REJECTS = {
    "drops-ref-audio": NO_REF,
    "empty-ref-audio": NO_REF,
    "blank-ref-audio": NO_REF,
    "blanks-ref-text": NO_TEXT,
    # Over a stored voice, these select another speaker-cache entry.
    "turns-off-xvec": PROFILE,
    "turns-off-xvec-with-ref-text": PROFILE,
    # The whole message, so its remedies stay in it.
    "turns-on-xvec": PROFILE
    + " 'x_vector_only_mode' in model_intermediate_buffer"
    + re.escape(
        " without a usable 'ref_audio' or a 'voice_clone_prompt' in the same buffer; stage 0 cannot see the first "
        "chunk, so even an unchanged value is rejected. Omit 'x_vector_only_mode' if the first chunk's "
        "additional_information already selects the voice (earlier buffers are not kept). Otherwise send the "
        "reference in this buffer, or a replacement prompt (meta.replace_streaming_prompt) whose "
        "additional_information carries the text, task_type ['Base'], 'x_vector_only_mode', and the voice: the "
        "stored 'speaker', or a reference with 'x_vector_only_mode' enabled or 'ref_text'"
    )
    + "$",
    "sets-voice-created-at": PROFILE,
    "clears-voice-created-at": PROFILE,
    "turns-on-xvec-with-blank-ref-audio": PROFILE,
    "turns-on-xvec-with-empty-vcp": PROFILE,
    "turns-on-xvec-with-cache-key": PROFILE,
    "turns-on-xvec-sets-base-task": PROFILE,
    "tuple-base-task-sets-voice-created-at": PROFILE,
    "tuple-base-task-drops-ref-audio": NO_REF,
    "empty-waveform": NO_REF,
    "turns-on-xvec-with-empty-waveform": PROFILE,
    "turns-on-xvec-with-empty-wire-waveform": PROFILE,
    "short-waveform": NO_REF,
    "turns-on-xvec-with-short-waveform": PROFILE,
    "turns-on-xvec-with-waveform-without-sample-rate": PROFILE,
    "turns-on-xvec-with-sample-rate-only": PROFILE,
    "turns-on-xvec-with-empty-waveform-before-usable": PROFILE,
    "clears-xvec": PROFILE,
    "sets-xvec-none": PROFILE,
    "sets-both-profile-keys": PROFILE
    + " 'x_vector_only_mode' and 'voice_created_at' in model_intermediate_buffer .*"
    + re.escape("Omit 'x_vector_only_mode' and 'voice_created_at' if")
    + ".*"
    + re.escape("carries the text, task_type ['Base'], 'x_vector_only_mode' and 'voice_created_at', and the voice"),
    "turns-on-xvec-blanks-speaker": NO_REF,
    "replaces-vcp": NO_TEXT,
    "drops-cached-artifacts": NO_REF,
    "drops-ref-ids": NO_TEXT,
    "drops-precomputed-ref-ids": NO_TEXT,
    "drops-speaker": NO_REF,
    "empty-speaker": NO_REF,
    "blanks-speaker": NO_REF,
    "array-ref-audio": NOT_INTACT,
    "tensor-ref-code": NOT_INTACT,
    "tensor-ref-ids": NOT_INTACT,
}


@pytest.mark.parametrize("name", list(_UPDATE_BUFFERS))
def test_plain_update_buffer_must_not_break_a_base_request(name):
    # A plain update keeps the first chunk's additional_information and Model Runner V2 lays the
    # buffer over it, so the update may re-send a usable reference but not clear one.
    update = {"prompt_token_ids": [0], "model_intermediate_buffer": _UPDATE_BUFFERS[name]}
    before = copy.deepcopy(update)
    if name in _UPDATE_REJECTS:
        with pytest.raises(ValueError, match=_UPDATE_REJECTS[name]):
            check_tts_update(update, [])
    else:
        assert check_tts_update(update, []) is update
    # The check reads a converted copy and leaves the caller's buffer as it is.
    assert _identical(update, before)


@pytest.mark.parametrize("name", [name for name in _UPDATE_BUFFERS if name not in _UPDATE_REJECTS])
@pytest.mark.parametrize("first", list(_FIRST_CHUNKS))
def test_accepted_plain_update_keeps_a_base_request_servable(first, name):
    # The Talker's view of a valid first chunk with an accepted update buffer still passes.
    info = _base(**_FIRST_CHUNKS[first])["additional_information"]
    buffer = _UPDATE_BUFFERS[name]
    assert _passes(_mrv2_view(info, buffer)[1])


@pytest.mark.parametrize(
    "update, error",
    [
        pytest.param(
            {"prompt_token_ids": [0], "model_intermediate_buffer": {"x_vector_only_mode": [True], **REPLACE}},
            NO_INPUT_TEXT,
            id="buffer-flag-only",
        ),
        pytest.param(
            {
                "prompt_token_ids": [0],
                "additional_information": REPLACE,
                "model_intermediate_buffer": {"x_vector_only_mode": [True]},
            },
            NO_INPUT_TEXT,
            id="info-flag-only",
        ),
        pytest.param(
            {
                "prompt_token_ids": [0],
                "additional_information": {"task_type": ["Base"], "ref_audio": AUDIO, "x_vector_only_mode": [True]},
                "model_intermediate_buffer": {"text": ["Next words."], **REPLACE},
            },
            NO_INPUT_TEXT,
            id="text-in-buffer-only",
        ),
        pytest.param(_base(x_vector_only_mode=[True], **REPLACE), NO_REF, id="without-voice"),
        # The engine core receives a tuple as a list, so the Talker runs this as Base.
        pytest.param(_buffered(_prompt(**REPLACE), task_type=("Base",)), NO_REF, id="buffer-tuple-base-task"),
        # The additional_information view is checked alone, so the mode must be there too.
        pytest.param(
            _buffered(_base(ref_audio=AUDIO), x_vector_only_mode=[True], **REPLACE), NO_TEXT, id="mode-only-in-buffer"
        ),
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, x_vector_only_mode=[True]), ref_audio=[""], **REPLACE),
            NO_REF,
            id="buffer-blanks-ref-audio",
        ),
        pytest.param(_base(ref_audio=AUDIO, x_vector_only_mode=[True], **REPLACE), None, id="xvec-ref-audio"),
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, x_vector_only_mode=[True]), **REPLACE),
            None,
            id="buffer-flag-xvec-ref-audio",
        ),
        # A replacing buffer may set the mode fields: the plain-update rule does not apply.
        pytest.param(
            _buffered(_base(ref_audio=AUDIO, ref_text=TEXT), x_vector_only_mode=[True], **REPLACE),
            None,
            id="buffer-xvec-over-icl",
        ),
        pytest.param(
            _base(ref_audio=AUDIO, ref_text=TEXT, x_vector_only_mode=[False], voice_created_at=[8], **REPLACE),
            None,
            id="icl-new-created-at",
        ),
        pytest.param(
            _base(voice_clone_prompt=VCP_SPK, x_vector_only_mode=[True], **REPLACE), None, id="xvec-embedding"
        ),
    ],
)
def test_replacing_update_needs_a_complete_prompt(update, error):
    # A replacing update installs both payloads, so it gets the first-submission checks: the text
    # and a valid Base voice must be in additional_information, not only the flag or the buffer.
    if error is None:
        assert check_tts_update(update, []) is update
    else:
        with pytest.raises(ValueError, match=error):
            check_tts_update(update, [])


def _cached_voice_builder(mode):
    # A Talker builder whose speaker cache holds the stored voice "stored" at voice_created_at 7.
    builder = _make_minimal_builder()
    builder._text_embedding = _stub_text_embedding(torch.nn.Parameter(torch.empty(0)))
    builder._text_tokenizer = lambda *_a, **_k: {"input_ids": torch.arange(8).reshape(1, -1)}
    builder._generate_icl_prompt = lambda **_kw: (torch.ones((1, 2, 4)), torch.ones((1, 4)))
    builder._speaker_cache = SpeakerEmbeddingCache()
    builder.speaker_generation = object()
    icl = mode == "icl"
    key = builder._speaker_cache.make_cache_key("stored", model_type=f"qwen3_tts_{mode}", created_at=7)
    builder._speaker_cache.put(
        key,
        {
            "ref_code": torch.ones((3, 2), dtype=torch.long) if icl else None,
            "ref_spk_embedding": torch.ones(4),
            "icl_mode": icl,
            "ref_text": "Words." if icl else None,
        },
    )
    return builder


CACHE_MISS = (ValueError, "speaker 'stored' was requested without ref_audio")


@pytest.mark.parametrize(
    "buffer, accepted, talker_error",
    [
        # talker_error None: the Talker serves the update from the speaker cache.
        pytest.param({"text": ["Next words."]}, True, None, id="next-text"),
        pytest.param(lambda xvec: {"x_vector_only_mode": [not xvec]}, False, CACHE_MISS, id="flips-mode"),
        # The check cannot see the first chunk's mode or timestamp, so even an unchanged value is rejected.
        pytest.param(lambda xvec: {"x_vector_only_mode": [xvec]}, False, None, id="keeps-mode"),
        pytest.param({"voice_created_at": [8]}, False, CACHE_MISS, id="new-created-at"),
        pytest.param({"voice_created_at": None}, False, CACHE_MISS, id="clears-created-at"),
        pytest.param({"voice_created_at": [7]}, False, None, id="keeps-created-at"),
        # The engine core receives a tuple as a list, so the Talker runs this as Base.
        pytest.param(
            {"task_type": ("Base",), "voice_created_at": [8]}, False, CACHE_MISS, id="tuple-base-task-new-created-at"
        ),
        # An inline waveform the Talker cannot decode is no reference.
        pytest.param(
            lambda xvec: {"x_vector_only_mode": [not xvec], "ref_audio": [[]]},
            False,
            (TypeError, "ref_audio missing sample_rate"),
            id="flips-mode-with-empty-waveform",
        ),
        pytest.param(
            lambda xvec: {"x_vector_only_mode": [not xvec], "ref_audio": [[SHORT_WAV, 24000]]},
            False,
            (ValueError, "ref_audio waveform too short"),
            id="flips-mode-with-short-waveform",
        ),
    ],
)
@pytest.mark.parametrize("mode", ["icl", "xvec"])
def test_plain_update_keeps_the_stored_voice_cache_entry(mode, buffer, accepted, talker_error):
    xvec = mode == "xvec"
    buffer = buffer(xvec) if callable(buffer) else buffer
    first = _base(speaker=["stored"], x_vector_only_mode=[xvec], voice_created_at=[7], non_streaming_mode=[False])
    first = first["additional_information"]
    builder = _cached_voice_builder(mode)
    # The first chunk alone is served from the speaker cache.
    builder.build_prompt_embeds(task_type="Base", info_dict=_mrv2_view(first, None)[1])
    assert builder._speaker_cache.stats()["hits"] == 1

    update = {"prompt_token_ids": [0], "model_intermediate_buffer": buffer}
    if accepted:
        assert check_tts_update(update, []) is update
    else:
        with pytest.raises(ValueError, match=PROFILE):
            check_tts_update(update, [])
    # build_prompt_embeds pops keys, so the update gets a fresh Talker view.
    talker_info = _mrv2_view(first, buffer)[1]
    assert talker_info["task_type"] == ["Base"]
    if talker_error is None:
        builder.build_prompt_embeds(task_type="Base", info_dict=talker_info)
        assert builder._speaker_cache.stats()["hits"] == 2
    else:
        with pytest.raises(talker_error[0], match=talker_error[1]):
            builder.build_prompt_embeds(task_type="Base", info_dict=talker_info)


KEEP_IF_IN_INFO = re.escape(
    "if the first chunk's additional_information already selects the voice (earlier buffers are not kept)"
)


@pytest.mark.parametrize("mode", ["icl", "xvec"])
def test_plain_update_drops_profile_keys_sent_only_in_an_earlier_buffer(mode):
    # Each plain update replaces the buffer, so leaving the fields out keeps only what the first
    # chunk's additional_information selects.
    xvec = mode == "xvec"
    first = _base(speaker=["stored"], non_streaming_mode=[False])
    info = first["additional_information"]
    first_buffer = {"x_vector_only_mode": [xvec], "voice_created_at": [7]}
    check_voice_clone_prompt({**first, "model_intermediate_buffer": first_buffer}, [])
    builder = _cached_voice_builder(mode)
    builder.build_prompt_embeds(task_type="Base", info_dict=_mrv2_view(info, first_buffer)[1])
    assert builder._speaker_cache.stats()["hits"] == 1
    with pytest.raises(ValueError, match=PROFILE + ".*" + KEEP_IF_IN_INFO):
        check_tts_update({"prompt_token_ids": [0], "model_intermediate_buffer": first_buffer}, [])
    for buffer in ({"text": ["Next words."]}, None):
        update = {"prompt_token_ids": [0], "model_intermediate_buffer": buffer}
        assert check_tts_update(update, []) is update
        with pytest.raises(ValueError, match="requested without ref_audio"):
            builder.build_prompt_embeds(task_type="Base", info_dict=_mrv2_view(info, buffer)[1])
    # A complete replacement carrying the fields in additional_information is served, and so are
    # the plain updates after it.
    replacement = _base(speaker=["stored"], non_streaming_mode=[False], text=["Next words."], **first_buffer, **REPLACE)
    assert check_tts_update(replacement, []) is replacement
    for buffer in (None, {"text": ["More words."]}):
        builder.build_prompt_embeds(
            task_type="Base", info_dict=_mrv2_view(replacement["additional_information"], buffer)[1]
        )
    assert builder._speaker_cache.stats()["hits"] == 3


_INLINE_REF_AUDIO = {
    "list": [WAV, 24000],
    "tuple": (WAV, 24000),
    "nested-list": [[WAV], 24000],
    "dict-array": {"array": WAV, "sampling_rate": 24000},
    "dict-wav": {"wav": WAV, "sr": 24000},
    "dict-audio": {"audio": WAV, "sample_rate": 24000},
    "wire": [_ref_audio_wire_waveform(np.asarray(WAV, dtype=np.float32)), 24000],
    "tensor-wire": [{"__tensor__": True, "data": bytes(4 * len(WAV)), "dtype": "float32", "shape": [len(WAV)]}, 24000],
    "empty": [],
    "empty-waveform": [[], 24000],
    "empty-wire": [EMPTY_WIRE, 24000],
    "empty-tensor-wire": [{"__tensor__": True, "data": b"", "dtype": "float32", "shape": [0]}, 24000],
    "empty-dict": {"array": [], "sampling_rate": 24000},
    "number": 24000,
    "samples-after-none": [None, WAV, 24000],
    "too-short": [[0.0] * 10, 24000],
    "512-samples": [[0.0] * 512, 24000],
    "1023-samples": [SHORT_WAV, 24000],
    "511-samples": [[0.0] * 511, 24000],
    "no-sample-rate": [[0.0] * 2048],
    "sample-rate-only": [24000],
    "bad-sample-rate": [WAV, 100],
}


@pytest.mark.parametrize("item", list(_INLINE_REF_AUDIO.values()), ids=list(_INLINE_REF_AUDIO))
def test_inline_ref_audio_counts_when_the_talker_decodes_it(item):
    # Stage 0 accepts an inline reference exactly when the Talker can decode what reaches it.
    info = _base(ref_audio=[item], x_vector_only_mode=[True])["additional_information"]
    before = copy.deepcopy(info)
    try:
        object.__new__(Qwen3TTSPromptEmbedsBuilder).normalize_ref_audio(_ipc(info)["ref_audio"][0])
        decoded = True
    except (TypeError, ValueError):
        decoded = False
    assert _passes(info) == decoded
    # The check reads a copy with an undecodable item dropped; the caller's item stays.
    assert _identical(info, before)


def _lists(value):
    # What the engine core receives: msgpack has no tuple type, so a tuple arrives as a list.
    if isinstance(value, (list, tuple)):
        return [_lists(v) for v in value]
    if isinstance(value, dict):
        return {key: _lists(v) for key, v in value.items()}
    return value


_TUPLE_BASE: dict[str, dict[str, Any]] = {
    "ref-audio": {"ref_audio": ("ref.wav",), "ref_text": ("Reference words.",)},
    "stored-speaker": {"speaker": ("stored",)},
    "embedding": {"voice_clone_prompt": ({"ref_spk_embedding": tuple(SPK)},), "x_vector_only_mode": (True,)},
    "waveform": {"ref_audio": ((tuple(WAV), 24000),), "x_vector_only_mode": (True,)},
}


@pytest.mark.parametrize("replace", [False, True], ids=["first-submission", "replacement"])
@pytest.mark.parametrize("task_type", [("Base",), ["Base"]], ids=["tuple-task", "list-task"])
@pytest.mark.parametrize("name", list(_TUPLE_BASE))
def test_tuple_fields_are_checked_as_the_lists_the_engine_receives(name, task_type, replace):
    # Stage 0 checks a tuple as the list the Talker reads, and returns the caller's prompt as it is.
    prompt = _prompt(task_type=task_type, **_TUPLE_BASE[name], **(REPLACE if replace else {}))
    before = copy.deepcopy(prompt)
    if replace:
        assert check_tts_update(prompt, []) is prompt
    else:
        assert check_voice_clone_prompt(prompt, []) is prompt
    assert _identical(prompt, before)
    received = _ipc(prompt["additional_information"])
    assert received == _lists(prompt["additional_information"])
    assert received["task_type"] == ["Base"]
    assert _passes(received)
    ref_audio = received.get("ref_audio")
    if not isinstance(ref_audio[0] if ref_audio else "", str):
        object.__new__(Qwen3TTSPromptEmbedsBuilder).normalize_ref_audio(ref_audio[0])


@pytest.mark.parametrize("mode", ["icl", "xvec"])
def test_tuple_stored_voice_is_served_from_the_speaker_cache(mode):
    # A first submission and a replacement with tuple fields select the cached stored voice.
    profile = {"speaker": ("stored",), "x_vector_only_mode": (mode == "xvec",), "voice_created_at": (7,)}
    first = _prompt(task_type=("Base",), non_streaming_mode=(False,), **profile)
    replacement = {
        **first,
        "additional_information": {**first["additional_information"], "text": ["Next words."], **REPLACE},
    }
    assert check_voice_clone_prompt(first, []) is first
    assert check_tts_update(replacement, []) is replacement
    builder = _cached_voice_builder(mode)
    for prompt in (first, replacement):
        talker_info = _mrv2_view(prompt["additional_information"], None)[1]
        builder.build_prompt_embeds(task_type=talker_info["task_type"][0], info_dict=talker_info)
    assert builder._speaker_cache.stats()["hits"] == 2
