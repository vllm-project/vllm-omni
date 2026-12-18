# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reverb-TTS pipeline: voices, languages, text preparation, prompts, seeds and checkpoint layouts."""

from __future__ import annotations

import json
from collections import OrderedDict
from unittest.mock import ANY, Mock

import numpy as np
import pytest
import torch
from huggingface_hub import HfApi
from tokenizers import Encoding, Tokenizer
from transformers import HiggsAudioV2TokenizerConfig, HiggsAudioV2TokenizerModel

import vllm_omni.diffusion.models.omnivoice.pipeline_reverb as pipeline_reverb
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.omnivoice.pipeline_reverb import ReverbPipeline, load_preset
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.omnivoice.duration import RuleDurationEstimator
from vllm_omni.model_executor.models.omnivoice.reverb_generator import ReverbGenerator
from vllm_omni.model_executor.models.omnivoice.reverb_utils import language_code
from vllm_omni.transformers_utils.configs.omnivoice import ReverbConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

TRANSCRIPT = "Good morning, it is lovely to see you."
CODES = torch.arange(8 * 30).remainder(1024).view(8, 30)
CONFIG = {
    "llm_config": {"hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16},
    "reverb": {"architecture": {"embedding_rank": 8}, "prefix_blocking": {"enabled": True}},
}


def _write_preset(folder, name="en_test", language="en", codes=CODES, transcript=TRANSCRIPT):
    folder.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "language": language, "transcript": transcript, "codes": codes.flatten().tolist()}
    (folder / f"{name}.json").write_text(json.dumps(data))


def _tokenizer() -> Mock:
    tokenizer = Mock(spec=Tokenizer)
    tokenizer.encode.side_effect = lambda text: Mock(spec=Encoding, ids=[1, 2, 3])
    return tokenizer


def _generator(generate) -> Mock:
    generator = Mock(spec=ReverbGenerator)
    generator.generate.side_effect = generate
    return generator


def _silence(prompts, sampler):
    return [torch.zeros(8, prompt.frames, dtype=torch.long) for prompt in prompts]


def _batch(*requests: OmniDiffusionRequest) -> DiffusionRequestBatch:
    return DiffusionRequestBatch(requests=list(requests))


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """A ReverbPipeline with the real front end and a stand-in tokenizer, generator and codec.

    Verbalis is stubbed, so the tests run without the optional extra.
    """
    _write_preset(tmp_path / "voices")
    pipe = object.__new__(ReverbPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.sample_rate = 24000
    pipe.config = ReverbConfig(**CONFIG)
    pipe.tokenizer = _tokenizer()
    pipe.duration_estimator = RuleDurationEstimator()
    pipe.audio_tokenizer = Mock(
        spec=HiggsAudioV2TokenizerModel,
        config=HiggsAudioV2TokenizerConfig(acoustic_model_config={"downsampling_ratios": [8, 5, 4, 2, 3]}),
    )
    pipe._speaker_cache = Mock()
    pipe._inline_reference_cache = OrderedDict()
    pipe.presets = {"en_test": load_preset(str(tmp_path / "voices" / "en_test.json"), 8, 1024)}
    pipe.decoder = lambda tokens: torch.ones(tokens.shape[0], 1, tokens.shape[-1] * 960)
    monkeypatch.setattr(pipeline_reverb, "verbalis_available", lambda: True)
    monkeypatch.setattr(pipeline_reverb, "prepare_text", lambda text, lang: f"{text} <{lang}>")
    return pipe


def _prepare(pipe, prompt, **extra):
    return pipe._prepare_request_input(prompt, OmniDiffusionSamplingParams(seed=5, extra_args=extra))


def test_preset_request_builds_the_reference_prompt(pipeline):
    """The preset's transcript is used as stored; the text is verbalized in the preset's language."""
    prepared = _prepare(pipeline, {"input": "I have 3 cats.", "voice": "EN_test"})

    assert not isinstance(prepared, DiffusionOutput), prepared
    (prompt,) = pipeline.tokenizer.encode.call_args.args
    assert prompt == (
        "<|denoise|><|lang_start|>en<|lang_end|><|instruct_start|>None<|instruct_end|>"
        f"<|text_start|>{TRANSCRIPT} I have 3 cats. <en><|text_end|>"
    )
    torch.testing.assert_close(prepared.reference, CODES)
    expected = RuleDurationEstimator().estimate_duration("I have 3 cats. <en>", TRANSCRIPT, CODES.shape[1])
    assert prepared.target_len == int(expected)
    assert (prepared.seed, prepared.reference_rms) == (5, 0.1)


def test_reference_text_is_prepared(pipeline):
    """A given ref_text is verbalized; OmniVoice's rule then ends it with a terminator."""
    prepared = _prepare(
        pipeline, {"input": "Hi.", "ref_audio_codes": CODES, "ref_text": "Twelve 12.", "lang": "Polish"}
    )
    (prompt,) = pipeline.tokenizer.encode.call_args.args
    assert "<|lang_start|>pl<|lang_end|>" in prompt
    assert "<|text_start|>Twelve 12. <pl>. Hi. <pl><|text_end|>" in prompt
    assert prepared.reference_rms is None


def test_asr_transcripts_are_cached_raw_and_prepared_per_request(pipeline):
    """The reference cache keeps the ASR transcript as heard; each request prepares it in its own language."""
    pipeline._transcribe_ref_audio = Mock(return_value="It costs 5 euros.")
    pipeline._encode_ref_audio = Mock(return_value=CODES)
    recording = (np.sin(np.linspace(0, 2000, 48000)).astype(np.float32) * 0.1, 24000)

    _prepare(pipeline, {"input": "Hallo.", "ref_audio": recording, "lang": "de"})
    assert "It costs 5 euros. <de>." in pipeline.tokenizer.encode.call_args.args[0]
    _prepare(pipeline, {"input": "Hola.", "ref_audio": recording, "lang": "es"})
    assert "It costs 5 euros. <es>." in pipeline.tokenizer.encode.call_args.args[0]
    _prepare(pipeline, {"input": "Hi.", "ref_audio": recording, "lang": "en"}, prepare_text=False)
    assert "It costs 5 euros. Hi.<|text_end|>" in pipeline.tokenizer.encode.call_args.args[0]

    pipeline._transcribe_ref_audio.assert_called_once()
    (cached,) = pipeline._inline_reference_cache.values()
    assert cached["ref_text"] == "It costs 5 euros."


def test_prepare_text_false_needs_no_verbalis(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline_reverb, "verbalis_available", lambda: False)
    error = _prepare(pipeline, {"input": "Hi.", "voice": "en_test"})
    assert "vllm-omni[reverb]" in error.error and error.error_status_code == 400

    prepared = _prepare(pipeline, {"input": "three cats", "voice": "en_test"}, prepare_text=False)
    assert pipeline.tokenizer.encode.call_args.args[0].endswith(f"{TRANSCRIPT} three cats<|text_end|>")
    assert not isinstance(prepared, DiffusionOutput)


@pytest.mark.parametrize(
    ("prompt", "extra", "message"),
    [
        ({"input": "Hi."}, {}, "needs a voice"),
        ({"input": "Hi.", "voice": "nobody"}, {}, "Unknown Reverb-TTS voice 'nobody'"),
        ({"input": "Hi.", "voice": "en_test", "ref_audio_codes": CODES}, {}, "not both"),
        ({"input": "Hi.", "voice": "en_test", "instruct": "male, whisper"}, {}, "instructions"),
        ({"input": "Hi.", "voice": "en_test", "lang": "Klingon"}, {}, "does not support language"),
        ({"input": "Hi.", "ref_audio_codes": CODES, "ref_text": "Hello."}, {}, "needs a language"),
        ({"input": "Hi.", "voice": "en_test"}, {"prepare_text": "no"}, "prepare_text must be a bool"),
        ({"input": "", "voice": "en_test"}, {}, "Empty text"),
    ],
)
def test_request_errors(pipeline, prompt, extra, message):
    error = _prepare(pipeline, prompt, **extra)
    assert isinstance(error, DiffusionOutput)
    assert message in error.error
    assert error.error_status_code == 400


def test_text_that_prepares_to_nothing_is_a_client_error(pipeline, monkeypatch):
    """Text that verbalizes to nothing, such as "()", is refused before generation."""
    monkeypatch.setattr(pipeline_reverb, "prepare_text", lambda text, lang: "")
    error = _prepare(pipeline, {"input": "()", "voice": "en_test"})
    assert isinstance(error, DiffusionOutput)
    assert "Empty text" in error.error
    assert error.error_status_code == 400


def test_preset_takes_keep_their_loudness(pipeline):
    """A preset's reference level leaves OmniVoice's post-processing at unit gain."""
    prepared = _prepare(pipeline, {"input": "Hi.", "voice": "en_test"})
    tone = 0.5 * np.sin(2 * np.pi * 300 * np.arange(2 * 24000) / 24000)
    audio = pipeline._postprocess_audio(torch.from_numpy(tone).float()[None], prepared.reference_rms)
    assert audio.abs().max().item() == pytest.approx(0.5, rel=1e-3)


def test_language_codes_and_names():
    assert [language_code(x) for x in ("en", "EN", "English", " polish ")] == ["en", "en", "en", "pl"]
    for unsupported in ("zh", "", None):
        with pytest.raises(ValueError, match="does not support language"):
            language_code(unsupported)


def test_forward_seeds_each_chunk_and_cuts_the_codec_tail(pipeline):
    """Chunk k of a request samples with seed + k, as the reference seeds a long text's pieces.

    Every take loses the codec's last 0.2 s.
    """
    seeds: list[int] = []

    def generate(prompts, sampler):
        assert sampler.steps == 3
        seeds.extend(prompt.seed for prompt in prompts)
        return [torch.zeros(8, prompt.frames, dtype=torch.long) for prompt in prompts]

    pipeline.generator = _generator(generate)
    long_text = "First sentence here. Second sentence here. Third one is here."
    params = OmniDiffusionSamplingParams(
        seed=40, num_inference_steps=3, extra_args={"audio_chunk_threshold": 0.5, "audio_chunk_duration": 1.0}
    )
    outputs = pipeline.forward(
        _batch(
            OmniDiffusionRequest(
                prompt={"input": long_text, "voice": "en_test"}, sampling_params=params, request_id="long"
            ),
            OmniDiffusionRequest(
                prompt={"input": "Hi.", "lang": "xx", "voice": "en_test"}, sampling_params=params, request_id="bad_lang"
            ),
        )
    )

    assert seeds[:2] == [40, 41] and seeds == list(range(40, 40 + len(seeds))) and len(seeds) > 2
    assert outputs[0].error is None and outputs[0].output.numel() > 0
    assert "does not support language" in outputs[1].error
    assert pipeline._decode_tokens(torch.zeros(1, 8, 10, dtype=torch.long)).shape[-1] == 10 * 960 - 4800


@pytest.mark.parametrize("seed", [-1, 2**63, 1.5, True, "7"])
def test_forward_rejects_bad_seeds_and_isolates_failures(pipeline, seed):
    """A bad seed, or a request whose preparation crashes, fails alone; the rest of the batch runs."""
    pipeline.generator = _generator(_silence)
    crash = Mock(side_effect=RuntimeError("codec exploded"))

    def request(request_id, **extra):
        params = OmniDiffusionSamplingParams(seed=None, extra_args={"seed": 3, **extra})
        return OmniDiffusionRequest(
            prompt={"input": "Hi.", "voice": "en_test"}, sampling_params=params, request_id=request_id
        )

    requests = [request("bad_seed", seed=seed), request("crash"), request("ok")]
    original = pipeline._prepare_request_input
    pipeline._prepare_request_input = lambda prompt, params: (
        crash() if params is requests[1].sampling_params else original(prompt, params)
    )

    bad_seed, crashed, ok = pipeline.forward(_batch(*requests))

    assert "seeds must be integers in [0, 2**63)" in bad_seed.error and bad_seed.error_status_code == 400
    assert crashed.error == "codec exploded" and crashed.error_status_code is None
    assert ok.error is None and ok.output.numel() > 0


def test_engine_warmup_runs_on_a_preset(pipeline):
    """The engine's startup request carries no voice; the pipeline warms up on a preset instead of failing.

    A local checkpoint without voices has nothing to warm up on, and nothing fails.
    """
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    engine = object.__new__(DiffusionEngine)
    engine.od_config = OmniDiffusionConfig(model="software-mansion/Reverb-TTS", model_class_name="ReverbPipeline")

    def warmup():
        request = DiffusionEngine._make_dummy_request(
            engine, height=512, width=512, guidance_scale=0.0, num_inference_steps=2
        )
        assert request is not None
        return request

    pipeline.generator = _generator(_silence)
    (out,) = pipeline.forward(_batch(warmup()))
    assert out.error is None and out.output.numel() > 0
    (prompt,), sampler = pipeline.generator.generate.call_args.args
    assert torch.equal(prompt.reference, pipeline.presets["en_test"].codes) and sampler.steps == 2

    pipeline.presets = {}
    pipeline.generator.generate.reset_mock()
    (out,) = pipeline.forward(_batch(warmup()))
    assert out.error is None and not pipeline.generator.generate.called


def test_offline_cache_snapshot_is_looked_up_at_the_release(tmp_path, monkeypatch):
    """HF_HUB_OFFLINE hands the pipeline the cached snapshot of the default branch in place of the repo id.

    A snapshot with the release layout is used as it is, as is any other folder.
    """
    from vllm_omni.model_executor.models.omnivoice.reverb_utils import release_snapshot
    from vllm_omni.transformers_utils import repo_utils

    calls = []

    def snapshot_download(repo, revision, allow_patterns):
        calls.append((repo, revision))
        return "/release"

    api = Mock(spec=HfApi)
    api.snapshot_download.side_effect = snapshot_download
    monkeypatch.setattr(repo_utils, "hf_api", lambda: api)
    snapshot = tmp_path / "models--software-mansion--Reverb-TTS" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")

    assert release_snapshot(str(snapshot), None, ["voices/*.json"]) == "/release"
    assert release_snapshot(str(snapshot), "main", ["voices/*.json"]) == "/release"
    assert calls == [("software-mansion/Reverb-TTS", "v1.0.0"), ("software-mansion/Reverb-TTS", "main")]
    (snapshot / "model").mkdir()
    assert release_snapshot(str(snapshot), None, []) == str(snapshot)
    assert release_snapshot(str(tmp_path), None, []) == str(tmp_path)


def test_codec_folder_is_the_pinned_repo_or_the_bundled_one(tmp_path, monkeypatch):
    """Reverb's codec is a pinned standalone repo (or a local copy of it); OmniVoice's is bundled."""
    from vllm_omni.model_executor.models.omnivoice.omnivoice_decoder import resolve_audio_tokenizer_path
    from vllm_omni.transformers_utils import repo_utils
    from vllm_omni.transformers_utils.configs.omnivoice import OmniVoiceConfig

    api = Mock(spec=HfApi)
    api.snapshot_download.return_value = "/codec"
    monkeypatch.setattr(repo_utils, "hf_api", lambda: api)
    reverb = ReverbConfig(**CONFIG)
    assert resolve_audio_tokenizer_path(reverb, "/release") == "/codec"
    api.snapshot_download.assert_called_once_with(
        "eustlb/higgs-audio-v2-tokenizer",
        revision=reverb.audio_tokenizer_revision,
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
    )
    local = ReverbConfig(**CONFIG, audio_tokenizer_id=str(tmp_path))
    assert resolve_audio_tokenizer_path(local, "/release") == str(tmp_path)
    assert resolve_audio_tokenizer_path(OmniVoiceConfig(), "/omnivoice") == "/omnivoice/audio_tokenizer"
    assert api.snapshot_download.call_count == 1


def test_two_stage_omnivoice_decoder_loads_the_bundled_codec(tmp_path, monkeypatch):
    """The registered two-stage OmniVoiceModel hands its decoder the codec folder, not the checkpoint root."""
    from vllm.config import ModelConfig, VllmConfig

    from vllm_omni.model_executor.models.omnivoice.omnivoice import OmniVoiceModel
    from vllm_omni.model_executor.models.omnivoice.omnivoice_decoder import OmniVoiceDecoder
    from vllm_omni.transformers_utils.configs.omnivoice import OmniVoiceConfig

    vllm_config = Mock(spec=VllmConfig)
    vllm_config.model_config = Mock(spec=ModelConfig, hf_config=OmniVoiceConfig(), model=str(tmp_path))
    vllm_config.model_config.model_stage = "omnivoice_decoder"
    load = Mock()
    monkeypatch.setattr(OmniVoiceDecoder, "load_weights", load)
    OmniVoiceModel(vllm_config=vllm_config).load_weights([])
    load.assert_called_once_with(str(tmp_path / "audio_tokenizer"), ANY)


def test_reverb_needs_a_single_diffusion_worker():
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    config = OmniDiffusionConfig(
        model="software-mansion/Reverb-TTS", parallel_config=DiffusionParallelConfig(tensor_parallel_size=2)
    )
    with pytest.raises(ValueError, match="single diffusion worker"):
        ReverbPipeline(od_config=config)


def test_reverb_runs_whole_requests_not_steps():
    """ReverbPipeline inherits OmniVoice's step methods, which drive OmniVoice's generator; it opts out."""
    from vllm_omni.diffusion.models.interface import supports_step_execution
    from vllm_omni.diffusion.models.omnivoice.pipeline_omnivoice import OmniVoicePipeline

    assert supports_step_execution(OmniVoicePipeline) is True
    assert supports_step_execution(ReverbPipeline) is False


def test_server_resolves_the_checkpoint_architecture_to_a_batching_pipeline(tmp_path):
    """The engine picks the pipeline from config.json's architecture and batches requests with it."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_engine import supports_request_batch
    from vllm_omni.diffusion.utils.pipeline_utils import resolve_pipeline_cls

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "omnivoice", "architectures": ["ReverbModel"]}))
    config = OmniDiffusionConfig(model=str(tmp_path), max_num_seqs=8)
    config.enrich_config()
    assert resolve_pipeline_cls(config) is ReverbPipeline
    assert supports_request_batch(config)


def test_resolve_checkpoint_layouts(tmp_path):
    """A release folder, a single checkpoint folder, or an error naming the fp16 weights; local folders ignore revision."""
    pipe = object.__new__(ReverbPipeline)
    object.__setattr__(pipe, "od_config", OmniDiffusionConfig(model=str(tmp_path), revision="some-tag"))
    release = tmp_path / "release"
    weights = release / "model" / "safetensors" / "fp16"
    weights.mkdir(parents=True)
    (weights / "config.json").write_text("{}")
    (release / "model" / "tokenizer.json").write_text("{}")
    assert pipe._resolve_checkpoint(str(release)) == (
        str(release),
        str(weights),
        str(release / "model" / "tokenizer.json"),
    )

    single = tmp_path / "single"
    single.mkdir()
    (single / "config.json").write_text("{}")
    (single / "tokenizer.json").write_text("{}")
    assert pipe._resolve_checkpoint(str(single)) == (str(single), str(single), str(single / "tokenizer.json"))

    with pytest.raises(FileNotFoundError, match="fp16 weights"):
        pipe._resolve_checkpoint(str(tmp_path / "release" / "model"))


def test_load_preset_validates_codes_and_language(tmp_path):
    _write_preset(tmp_path, "ok", language="de")
    preset = load_preset(str(tmp_path / "ok.json"), 8, 1024)
    assert (preset.language, preset.transcript, tuple(preset.codes.shape)) == ("de", TRANSCRIPT, (8, 30))

    _write_preset(tmp_path, "odd", codes=torch.zeros(7, dtype=torch.long))
    _write_preset(tmp_path, "masked", codes=torch.full((8, 2), 1024))
    _write_preset(tmp_path, "fractional", codes=torch.full((8, 2), 0.5))
    _write_preset(tmp_path, "chinese", language="zh")
    (tmp_path / "no_codes.json").write_text(json.dumps({"transcript": TRANSCRIPT, "language": "en"}))
    cases = (
        ("odd", "8 x frames"),
        ("masked", "8 x frames"),
        ("fractional", "8 x frames"),
        ("chinese", "does not support"),
        ("no_codes", "codes, transcript and language"),
    )
    for name, message in cases:
        with pytest.raises(ValueError, match=message):
            load_preset(str(tmp_path / f"{name}.json"), 8, 1024)
