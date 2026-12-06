# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serving-layer regressions for the Audex zero-codec-token contract.

A zero-codec-token (or phase-invalid TTA) request reaches the serving layer
as a stream whose only audio payloads are zero-size tensors. The streaming
generator must not turn that into a header-only/empty successful stream: the
raw-bytes generator raises (before any WAV header), and the SSE wrapper
surfaces ``speech.audio.error`` instead of ``speech.audio.done``. The
contract covers both audex pipelines (``audex`` TTS and ``audex_tta``).
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.config.stage_config import StagePipelineConfig
from vllm_omni.entrypoints.openai.protocol.audio import AudioResponse, OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

# Serving-layer only: the engine is stubbed, so these run on the CPU lane
# alongside the other tests/entrypoints/openai_api suites.
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _serving(model_type: str = "audex") -> OmniOpenAIServingSpeech:
    from vllm_omni.entrypoints.openai.tts_adapters import resolve_adapter
    from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext

    serving = OmniOpenAIServingSpeech.__new__(OmniOpenAIServingSpeech)
    serving._tts_model_type = model_type
    adapter_cls = resolve_adapter(model_type)
    serving._adapter = adapter_cls(SpeechServingContext(server=serving)) if adapter_cls is not None else None
    return serving


def _result(audio: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(multimodal_output={"model_outputs": audio, "sr": torch.tensor(16000, dtype=torch.int32)})


async def _gen(*results):
    for res in results:
        yield res


async def _collect(chunks):
    out = []
    async for chunk in chunks:
        out.append(chunk)
    return out


@pytest.mark.parametrize("model_type", ["audex", "audex_tta"])
def test_audex_adapters_reject_empty_audio_in_both_modes(model_type):
    adapter = _serving(model_type)._adapter
    for validate in (adapter.validate_stream_audio, adapter.validate_nonstreaming_audio):
        validate(has_audio=True)
        with pytest.raises(ValueError, match="no audio"):
            validate(has_audio=False)


def test_other_adapters_accept_empty_audio_in_both_modes():
    adapter = _serving("qwen3_tts")._adapter
    adapter.validate_stream_audio(has_audio=False)
    adapter.validate_nonstreaming_audio(has_audio=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["audex", "audex_tta"])
async def test_raw_stream_raises_on_empty_audio_before_any_header(model_type):
    serving = _serving(model_type)
    chunks = serving._generate_audio_chunks(
        _gen(_result(torch.empty(0)), _result(torch.empty(0))),
        request_id="req-empty",
        response_format="wav",
    )
    with pytest.raises(ValueError, match="no audio"):
        await _collect(chunks)


@pytest.mark.asyncio
async def test_raw_stream_yields_audio_normally_when_non_empty():
    serving = _serving()
    chunks = serving._generate_audio_chunks(
        _gen(_result(torch.zeros(320)), _result(torch.empty(0))),
        request_id="req-ok",
        response_format="wav",
    )
    collected = await _collect(chunks)
    # WAV header + one PCM chunk; the trailing empty chunk is skipped silently.
    assert len(collected) == 2
    assert collected[0][:4] == b"RIFF"
    assert len(collected[1]) == 320 * 2  # int16 PCM


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["audex", "audex_tta"])
async def test_sse_stream_emits_error_not_done_on_empty_audio(model_type):
    serving = _serving(model_type)
    events = serving._generate_audio_sse_events(
        _gen(_result(torch.empty(0))),
        request_id="req-empty",
        response_format="pcm",
    )
    collected = await _collect(events)
    assert any("speech.audio.error" in event for event in collected)
    assert not any("speech.audio.done" in event for event in collected)


@pytest.mark.asyncio
async def test_non_audex_empty_chunks_keep_legacy_behavior():
    """Other models keep their existing semantics (no new rejection)."""
    serving = _serving(model_type="qwen3_tts")
    chunks = serving._generate_audio_chunks(
        _gen(_result(torch.empty(0))),
        request_id="req-other",
        response_format="pcm",
    )
    await _collect(chunks)  # must not raise


def _nonstreaming_serving(model_type: str, audio: torch.Tensor, mocker) -> OmniOpenAIServingSpeech:
    serving = _serving(model_type)
    serving._speech_output_policies = {}
    serving._prepare_speech_generation = mocker.AsyncMock(return_value=("req-full", _gen(_result(audio)), {}))
    serving.create_audio = mocker.MagicMock(return_value=AudioResponse(audio_data=b"wav", media_type="audio/wav"))
    return serving


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", ["audex", "audex_tta"])
async def test_nonstreaming_rejects_empty_audio(model_type, mocker):
    serving = _nonstreaming_serving(model_type, torch.empty(0), mocker)
    with pytest.raises(ValueError, match="no audio"):
        await serving._generate_audio_bytes(OpenAICreateSpeechRequest(input="Hello world."))
    serving.create_audio.assert_not_called()


@pytest.mark.asyncio
async def test_nonstreaming_encodes_non_empty_audio(mocker):
    serving = _nonstreaming_serving("audex", torch.zeros(320), mocker)
    result = await serving._generate_audio_bytes(OpenAICreateSpeechRequest(input="Hello world."))
    assert result == (b"wav", "audio/wav")
    assert serving.create_audio.call_args.args[0].audio_tensor.size == 320


@pytest.mark.asyncio
async def test_non_audex_nonstreaming_empty_audio_keeps_legacy_behavior(mocker):
    serving = _nonstreaming_serving("qwen3_tts", torch.empty(0), mocker)
    result = await serving._generate_audio_bytes(OpenAICreateSpeechRequest(input="Hello world."))
    assert result == (b"wav", "audio/wav")
    assert serving.create_audio.call_args.args[0].audio_tensor.size == 0


# ---------------------------------------------------------------- CFG serving surface

import re  # noqa: E402

from vllm_omni.entrypoints.openai.tts_adapters.audex import AudexAdapter  # noqa: E402


def _adapter() -> AudexAdapter:
    return AudexAdapter.__new__(AudexAdapter)


def _speech_request(**extra_params) -> OpenAICreateSpeechRequest:
    payload: dict[str, Any] = {"model": "audex", "input": "Hello world."}
    if extra_params:
        payload["extra_params"] = extra_params
    return OpenAICreateSpeechRequest(**payload)


class _MarkerTokenizer:
    """Special markers count one token; words and punctuation split."""

    _TOKEN_RE = re.compile(r"<unk>|<\|[^|]*\|>|<[a-z_]+>|\w+|[^\w\s]")

    def encode(self, text: str) -> list[int]:
        return [0] * len(self._TOKEN_RE.findall(text))


class TestAudexCfgValidation:
    def test_no_cfg_scale_accepted(self):
        assert _adapter().validate(_speech_request()) is None

    @pytest.mark.parametrize("scale", [1.0, 1.5, 3.0, 10.0])
    def test_in_range_scale_accepted(self, scale):
        assert _adapter().validate(_speech_request(cfg_scale=scale)) is None

    @pytest.mark.parametrize("scale", [0.5, 0.0, -1.0, 10.5, "big"])
    def test_out_of_range_or_malformed_scale_rejected(self, scale):
        error = _adapter().validate(_speech_request(cfg_scale=scale))
        assert error is not None and "cfg_scale" in error

    def test_explicit_null_scale_treated_as_absent(self):
        assert _adapter().validate(_speech_request(cfg_scale=None)) is None
        serving = TestAudexCfgInjection()._serving_with_fake_tokenizer()
        params = SimpleNamespace(extra_args={"cfg_scale": None})
        out = serving._adapter._inject_audex_cfg_pair_args("req-1", {"prompt": "p"}, params)
        assert out.extra_args == {}

    @pytest.mark.parametrize("key", ["cfg_role", "cfg_pair_id", "cfg_null_prompt"])
    def test_internal_cfg_keys_rejected(self, key):
        error = _adapter().validate(_speech_request(**{key: "x"}))
        assert error is not None and key in error


class TestAudexCfgInjection:
    def _serving_with_fake_tokenizer(self):
        serving = _serving()
        serving._adapter._get_tokenizer = lambda: _MarkerTokenizer()
        return serving

    def _cond_prompt(self, text: str = "Hello world.") -> str:
        from vllm_omni.model_executor.models.audex.prompt import build_cond_prompt

        return build_cond_prompt(text)

    def test_no_extra_args_is_untouched(self):
        serving = self._serving_with_fake_tokenizer()
        params = SimpleNamespace(extra_args=None)
        out = serving._adapter._inject_audex_cfg_pair_args("req-1", {"prompt": self._cond_prompt()}, params)
        assert out.extra_args is None
        assert params.extra_args is None

    def test_scale_one_leaves_params_byte_identical(self):
        serving = self._serving_with_fake_tokenizer()
        params = SimpleNamespace(extra_args={"cfg_scale": 1.0})
        out = serving._adapter._inject_audex_cfg_pair_args("req-1", {"prompt": self._cond_prompt()}, params)
        assert out.extra_args == {}

    def test_guided_request_gains_pair_contract(self):
        serving = self._serving_with_fake_tokenizer()
        params = SimpleNamespace(extra_args={"cfg_scale": 1.5})
        cond = self._cond_prompt("Some transcription text here.")
        out = serving._adapter._inject_audex_cfg_pair_args("req-42", {"prompt": cond}, params)

        extra = out.extra_args
        assert extra["cfg_scale"] == 1.5
        assert extra["cfg_role"] == "cond"
        assert extra["cfg_pair_id"] == "req-42"
        null_prompt = extra["cfg_null_prompt"]
        assert "<unk>" in null_prompt
        assert "Some transcription" not in null_prompt
        tok = _MarkerTokenizer()
        assert len(tok.encode(null_prompt)) == len(tok.encode(cond))

    def test_missing_text_prompt_raises(self):
        serving = self._serving_with_fake_tokenizer()
        params = SimpleNamespace(extra_args={"cfg_scale": 1.5})
        with pytest.raises(ValueError, match="adapter-built text prompt"):
            serving._adapter._inject_audex_cfg_pair_args("req-1", {"prompt_token_ids": [1]}, params)

    def test_injection_never_mutates_input_params(self):
        """The input may be the engine's SHARED default params (review P2):
        pair state must land only on the returned clone."""
        serving = self._serving_with_fake_tokenizer()
        shared = SimpleNamespace(extra_args={"cfg_scale": 1.5}, temperature=0.1)
        out = serving._adapter._inject_audex_cfg_pair_args("req-7", {"prompt": self._cond_prompt()}, shared)
        assert out is not shared
        assert shared.extra_args == {"cfg_scale": 1.5}
        assert shared.temperature == 0.1
        assert out.extra_args["cfg_pair_id"] == "req-7"
        assert out.temperature == 0.05


class TestAudexStageDetection:
    """audex_omni is speech-capable only alongside the speech decoder."""

    def _serving_with_stages(self, stages: list[str]) -> OmniOpenAIServingSpeech:
        serving = OmniOpenAIServingSpeech.__new__(OmniOpenAIServingSpeech)
        serving.engine_client = SimpleNamespace(
            stage_configs=[SimpleNamespace(engine_args=SimpleNamespace(model_stage=s)) for s in stages]
        )
        return serving

    def test_full_pipeline_detected_as_tts(self):
        serving = self._serving_with_stages(["audex_omni", "audex_code2wav"])
        stage = serving._find_tts_stage()
        assert stage is not None and stage.engine_args.model_stage == "audex_omni"

    def test_thinker_only_not_detected_as_tts(self):
        serving = self._serving_with_stages(["audex_omni"])
        assert serving._find_tts_stage() is None

    def test_tts_pipeline_still_detected(self):
        serving = self._serving_with_stages(["audex_thinker", "audex_code2wav"])
        stage = serving._find_tts_stage()
        assert stage is not None and stage.engine_args.model_stage == "audex_thinker"

    def test_typed_pipeline_detected_without_legacy_engine_args(self):
        serving = OmniOpenAIServingSpeech.__new__(OmniOpenAIServingSpeech)
        stages = [
            SimpleNamespace(
                stage_pipeline_config=StagePipelineConfig(stage_id=index, model_stage=model_stage),
                model_config=SimpleNamespace(model_arch=None),
                worker_type="generation",
            )
            for index, model_stage in enumerate(("audex_thinker", "audex_code2wav"))
        ]
        serving.engine_client = SimpleNamespace(stage_configs=stages)

        stage = serving._find_tts_stage()
        serving._tts_stage = stage

        assert stage is stages[0]
        assert serving._detect_tts_model_type() == "audex"


def test_guided_injection_sets_guided_temperature():
    """Guided requests decode at the measured CFG temperature (0.05)."""

    serving = TestAudexCfgInjection()._serving_with_fake_tokenizer()
    cond = TestAudexCfgInjection()._cond_prompt()
    params = SimpleNamespace(extra_args={"cfg_scale": 1.5}, temperature=0.1)
    out = serving._adapter._inject_audex_cfg_pair_args("req-1", {"prompt": cond}, params)
    assert out.temperature == 0.05

    unguided = SimpleNamespace(extra_args={"cfg_scale": 1.0}, temperature=0.1)
    out = serving._adapter._inject_audex_cfg_pair_args("req-2", {"prompt": cond}, unguided)
    assert out.temperature == 0.1


@pytest.mark.parametrize("temperature", [0.0, 0.3])
def test_guided_injection_keeps_explicit_temperature(temperature):
    """A caller-supplied temperature (including 0 = greedy) wins over the CFG default."""
    serving = TestAudexCfgInjection()._serving_with_fake_tokenizer()
    cond = TestAudexCfgInjection()._cond_prompt()
    params = SimpleNamespace(extra_args={"cfg_scale": 1.5}, temperature=temperature)
    out = serving._adapter._inject_audex_cfg_pair_args("req-1", {"prompt": cond}, params, explicit_temperature=True)
    assert out.temperature == temperature
    assert out.extra_args["cfg_role"] == "cond"


def test_typed_full_pipeline_uses_full_checkpoint_tokenizer(mocker):
    from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext

    serving = OmniOpenAIServingSpeech.__new__(OmniOpenAIServingSpeech)
    serving._tts_stage = SimpleNamespace(
        stage_pipeline_config=StagePipelineConfig(stage_id=0, model_stage="audex_omni"),
        model_config=SimpleNamespace(model_arch=None),
        worker_type="ar",
    )
    serving.engine_client = SimpleNamespace(
        model_config=SimpleNamespace(model="/models/audex"),
    )
    ensure_snapshot = mocker.patch(
        "vllm_omni.model_executor.models.audex.checkpoint.ensure_audex_snapshot",
        return_value="/snapshots/audex",
    )
    from_pretrained = mocker.patch("transformers.PreTrainedTokenizerFast.from_pretrained", return_value=object())

    adapter = AudexAdapter(SpeechServingContext(server=serving, engine_client=serving.engine_client))
    adapter._get_tokenizer()

    ensure_snapshot.assert_called_once_with("/models/audex", profile="full")
    from_pretrained.assert_called_once_with("/snapshots/audex/checkpoint_folder_full")


# ---------------------------------------------------------------- TTA serving surface

from vllm_omni.entrypoints.openai.tts_adapters import resolve_adapter  # noqa: E402
from vllm_omni.entrypoints.openai.tts_adapters.audex_tta import AudexTTAAdapter  # noqa: E402


def _tta_adapter() -> AudexTTAAdapter:
    return AudexTTAAdapter.__new__(AudexTTAAdapter)


class _TTAVocabTokenizer(_MarkerTokenizer):
    """Marker tokenizer + a full audiocodec vocab for phase-id building."""

    def get_vocab(self):
        vocab = {"<audiogen_start>": 7, "<audiogen_end>": 8}
        for n in range(8192):
            vocab[f"<audiocodec_{n}>"] = 1000 + n
        return vocab


class TestAudexTTAAdapterValidation:
    def test_default_caption_accepted(self):
        assert _tta_adapter().validate(_speech_request()) is None

    def test_empty_caption_rejected(self):
        req = _speech_request()
        req.input = "  "
        assert _tta_adapter().validate(req) is not None

    @pytest.mark.parametrize("scale", [1.0, 3.0, 10.0])
    def test_in_range_scale_accepted(self, scale):
        assert _tta_adapter().validate(_speech_request(cfg_scale=scale)) is None

    @pytest.mark.parametrize("scale", [0.5, 10.5, "big"])
    def test_out_of_range_scale_rejected(self, scale):
        error = _tta_adapter().validate(_speech_request(cfg_scale=scale))
        assert error is not None and "cfg_scale" in error

    @pytest.mark.parametrize("key", ["cfg_role", "cfg_pair_id", "cfg_null_prompt", "tta_rvq"])
    def test_internal_keys_rejected(self, key):
        error = _tta_adapter().validate(_speech_request(**{key: "x"}))
        assert error is not None and key in error


class TestAdapterRouting:
    def test_tta_adapter_resolves_by_model_type(self):
        adapter_cls = resolve_adapter("audex_tta")
        assert adapter_cls is AudexTTAAdapter
        assert adapter_cls.stage_keys == frozenset({"audex_tta_thinker"})

    def test_tts_adapter_never_selects_tta_stage(self):
        assert "audex_tta_thinker" not in AudexAdapter.stage_keys
        assert not (AudexAdapter.stage_keys & AudexTTAAdapter.stage_keys)

    def test_detection_separates_tts_and_tta(self):
        tta_serving = TestAudexStageDetection()._serving_with_stages(["audex_tta_thinker", "audex_xcodec"])
        tta_serving._tts_stage = tta_serving._find_tts_stage()
        assert tta_serving._tts_stage.engine_args.model_stage == "audex_tta_thinker"
        assert tta_serving._detect_tts_model_type() == "audex_tta"

        tts_serving = TestAudexStageDetection()._serving_with_stages(["audex_thinker", "audex_code2wav"])
        tts_serving._tts_stage = tts_serving._find_tts_stage()
        assert tts_serving._detect_tts_model_type() == "audex"


class TestAudexTTAInjection:
    def _serving(self):
        serving = _serving(model_type="audex_tta")
        serving._adapter._get_tokenizer = lambda: _TTAVocabTokenizer()
        serving._adapter._tta_rvq = None
        return serving

    def _prompt(self):
        from vllm_omni.model_executor.models.audex.prompt import build_tta_cond_prompt

        return {"prompt": build_tta_cond_prompt("Rain on a tin roof.")}

    def test_default_injection_applies_rvq_and_cfg3(self):
        serving = self._serving()
        params = SimpleNamespace(extra_args=None)
        out = serving._adapter._inject_audex_tta_args("req-9", self._prompt(), params)

        extra = out.extra_args
        rvq = extra["tta_rvq"]
        assert len(rvq["phase_token_ids"]) == 4
        assert all(len(ids) == 1024 for ids in rvq["phase_token_ids"])
        assert (rvq["start_tid"], rvq["end_tid"]) == (7, 8)
        assert rvq["codec_cap"] == 4000 and rvq["start_in_prompt"] is True
        assert extra["cfg_scale"] == 3.0
        assert extra["cfg_role"] == "cond" and extra["cfg_pair_id"] == "req-9"
        assert "<unk>" in extra["cfg_null_prompt"]

    def test_explicit_scale_one_disables_cfg_but_keeps_rvq(self):
        serving = self._serving()
        params = SimpleNamespace(extra_args={"cfg_scale": 1.0})
        out = serving._adapter._inject_audex_tta_args("req-1", self._prompt(), params)
        assert "tta_rvq" in out.extra_args
        assert "cfg_scale" not in out.extra_args
        assert "cfg_role" not in out.extra_args

    def test_rvq_contract_cached_per_process(self):
        serving = self._serving()
        out_a = serving._adapter._inject_audex_tta_args("a", self._prompt(), SimpleNamespace(extra_args=None))
        out_b = serving._adapter._inject_audex_tta_args("b", self._prompt(), SimpleNamespace(extra_args=None))
        assert out_a.extra_args["tta_rvq"] is out_b.extra_args["tta_rvq"]

    def test_injection_never_mutates_input_params(self):
        """The default online path hands the injector an element of the
        engine's SHARED default_sampling_params_list (review P2): the
        per-request pair state must land only on the returned clone."""
        serving = self._serving()
        shared = SimpleNamespace(extra_args=None)
        out_1 = serving._adapter._inject_audex_tta_args("req-1", self._prompt(), shared)
        out_2 = serving._adapter._inject_audex_tta_args("req-2", self._prompt(), shared)
        assert shared.extra_args is None
        assert out_1 is not shared and out_2 is not shared
        assert out_1.extra_args["cfg_pair_id"] == "req-1"
        assert out_2.extra_args["cfg_pair_id"] == "req-2"
