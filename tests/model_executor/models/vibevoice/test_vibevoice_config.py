# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Portable CPU contracts."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoConfig, PreTrainedTokenizerFast
from transformers.models.vibevoice_acoustic_tokenizer.feature_extraction_vibevoice_acoustic_tokenizer import (
    VibeVoiceAcousticTokenizerFeatureExtractor,
)
from vllm.config import ModelConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.processing import InputProcessingContext
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs

from vllm_omni.config.stage_config import _DEPLOY_DIR, load_deploy_config, merge_pipeline_deploy
from vllm_omni.model_executor.models.registry import OmniModelRegistry
from vllm_omni.model_executor.models.vibevoice.pipeline import VIBEVOICE_PIPELINE
from vllm_omni.model_executor.models.vibevoice.prompt import (
    AUDIO_BOS,
    AUDIO_EOS,
    AUDIO_TOKEN,
    AUDIO_TOKEN_ID,
    check_reference_prompt,
    render_vibevoice_prompt,
)
from vllm_omni.transformers_utils.configs.vibevoice import VibeVoiceConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ARCH = "VibeVoiceForConditionalGeneration"


@pytest.fixture
def processor(tmp_path, mocker, request):
    config = VibeVoiceConfig(
        text_config={"hidden_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 8},
        audio_bos_token_id=1,
        audio_eos_token_id=2,
        audio_token_id=3,
        eos_token_id=4,
        pad_token_id=4,
    )
    config.save_pretrained(tmp_path)
    VibeVoiceAcousticTokenizerFeatureExtractor(pad_to_multiple_of=3200).save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"<unk>": 0, AUDIO_BOS: 1, AUDIO_EOS: 2, AUDIO_TOKEN: 3, "<|endoftext|>": 4}, unk_token="<unk>")
        )
    )
    mm_config = MultiModalConfig(limit_per_prompt={"audio": getattr(request, "param", 1)})
    model_config = mocker.Mock(
        spec=ModelConfig,
        model=str(tmp_path),
        revision=None,
        hf_config=AutoConfig.from_pretrained(tmp_path),
        multimodal_config=mm_config,
    )
    model_config.get_multimodal_config.return_value = mm_config
    model_cls = OmniModelRegistry._try_load_model_cls(ARCH)
    assert model_cls is not None
    return model_cls._processor_factory.build_processor(InputProcessingContext(model_config, tokenizer))


def _apply(processor, ids, audio, cache=None, **kwargs):
    items = processor.info.parse_mm_data({"audio": audio})
    return processor.apply(
        ProcessorInputs(prompt=ids, mm_data_items=items, cache=cache, hf_processor_mm_kwargs=kwargs),
        TimingContext(enabled=False),
    )


def test_native_config_and_legacy_rejection():
    data = {"text_config": {"model_type": "qwen2", "hidden_size": 32}, "diffusion_head_config": {"hidden_size": 32}}
    original = deepcopy(data)
    config = VibeVoiceConfig(**data)
    assert data == original
    assert config.get_text_config().hidden_size == config.diffusion_head_config.hidden_size == 32
    with pytest.raises(ValueError, match="native HF schema"):
        VibeVoiceConfig(decoder_config={})
    with pytest.raises(ValueError, match="hidden_size"):
        VibeVoiceConfig(text_config={"hidden_size": 32}, diffusion_head_config={"hidden_size": 64})


def test_registration_and_deploy():
    model_cls = OmniModelRegistry._try_load_model_cls(ARCH)
    assert model_cls is not None and model_cls.get_placeholder_str("audio", 0) == AUDIO_TOKEN
    stage = merge_pipeline_deploy(VIBEVOICE_PIPELINE, load_deploy_config(_DEPLOY_DIR / "vibevoice.yaml"))[0]
    args = stage.yaml_engine_args
    # VibeVoice is eager-only: graph, async scheduling and prefix caching must stay off.
    assert args["enforce_eager"] and not args["async_scheduling"] and not args["enable_prefix_caching"]
    assert args["use_v2_model_runner"] and args["max_num_seqs"] == 4
    assert args["recompute_preemption"] == "fail"


def test_supported_runtime():
    from vllm_omni.model_executor.models.vibevoice.vibevoice import _check_supported_config

    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, use_v2_model_runner=True),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        speculative_config=None,
    )
    _check_supported_config(config)
    for obj, attr, bad, message in (
        (config.model_config, "use_v2_model_runner", False, "runner V1"),
        (config.model_config, "enforce_eager", False, "eager"),
        (config.cache_config, "cache_dtype", "fp8", "quantized KV"),
        (config.cache_config, "enable_prefix_caching", True, "prefix"),
        (config.scheduler_config, "async_scheduling", True, "async"),
        (config.parallel_config, "tensor_parallel_size", 2, "parallelism"),
        (config.parallel_config, "pipeline_parallel_size", 2, "parallelism"),
        (config, "speculative_config", object(), "speculative"),
    ):
        original = getattr(obj, attr)
        setattr(obj, attr, bad)
        with pytest.raises(ValueError, match=message):
            _check_supported_config(config)
        setattr(obj, attr, original)


def test_prompt():
    prompt = render_vibevoice_prompt("Hello.")
    assert prompt.count(AUDIO_TOKEN) == 1 and prompt.endswith(AUDIO_BOS)
    assert "Speaker 0: Hello.\n" in prompt
    no_voice = render_vibevoice_prompt("Hello.", reference=False)
    assert AUDIO_TOKEN not in no_voice and "Voice input" not in no_voice and no_voice.endswith(AUDIO_BOS)
    for invalid in ("", "  ", AUDIO_TOKEN):
        with pytest.raises(ValueError):
            render_vibevoice_prompt(invalid)
    # vLLM skips the multimodal processor without audio, so the stage-0 transform rejects stray placeholders.
    audio = {"audio": (np.zeros(3200, dtype=np.float32), 24000)}
    for ok in (no_voice, {"prompt": no_voice}, {"prompt": prompt, "multi_modal_data": audio}):
        assert check_reference_prompt(ok, []) is ok
    for bad in (prompt, {"prompt": prompt, "multi_modal_data": {}}, {"prompt_token_ids": [1, AUDIO_TOKEN_ID, 2]}):
        with pytest.raises(ValueError, match="no audio"):
            check_reference_prompt(bad, [])


def test_reference_lengths_and_cache_hit(processor, mocker):
    ids = [1, 3, 2, 1]
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    extract = mocker.spy(processor, "_call_hf_processor")
    for n in (3200, 3201):
        audio = (np.linspace(-0.1, 0.1, n, dtype=np.float32), 24000)
        first = _apply(processor, ids, audio, cache)
        calls = extract.call_count
        cached = _apply(processor, ids, audio, cache)
        assert extract.call_count == calls  # A real cache hit, not another extraction.
        count = (n + 3199) // 3200
        data = cached["mm_kwargs"].get_data()
        assert data["audio_num_tokens"].tolist() == [count] and data["audio_num_tokens"].device.type == "cpu"
        assert data["input_values"].shape == (1, 1, count * 3200)
        assert cached["prompt_token_ids"] == first["prompt_token_ids"]
        assert cached["mm_placeholders"]["audio"][0].length == count
        torch.testing.assert_close(data["input_values"], first["mm_kwargs"].get_data()["input_values"], atol=0, rtol=0)
    assert ids == [1, 3, 2, 1]


def test_reference_seed_field_and_identity(processor):
    ids = [1, 3, 2, 1]
    audio = (np.linspace(-0.1, 0.1, 3200, dtype=np.float32), 24000)
    results = {
        s: _apply(processor, ids, audio, **({} if s is None else {"reference_seed": s})) for s in (None, 0, 7, -7)
    }
    seeds = {s: r["mm_kwargs"].get_data()["audio_seed"] for s, r in results.items()}
    assert seeds[None].tolist() == [[0, 0]] and seeds[0].tolist() == [[1, 0]]
    assert seeds[7].tolist() == [[1, 7]] and seeds[-7].tolist() == [[1, -7]]
    assert seeds[7].dtype == torch.int64 and seeds[7].device.type == "cpu"
    # The encoder cache is keyed by this identity: a sampled embedding must never be shared across seeds.
    ids_by_seed = {s: r["mm_hashes"]["audio"][0] for s, r in results.items()}
    assert len(set(ids_by_seed.values())) == len(ids_by_seed)
    assert _apply(processor, ids, audio, reference_seed=7)["mm_hashes"]["audio"][0] == ids_by_seed[7]
    for bad in (True, 1.5, "1", 2**63, -(2**63) - 1):
        with pytest.raises(ValueError, match="64-bit"):
            _apply(processor, ids, audio, reference_seed=bad)
    with pytest.raises(ValueError, match="overrides"):
        _apply(processor, ids, audio, reference_seed=1, sampling_rate=16000)


def test_reference_resampling_and_rejection(processor):
    ids = [1, 3, 2, 1]
    # 4800 samples at 16 kHz -> 7200 at 24 kHz -> 3 tokens (2 without resampling).
    result = _apply(processor, ids, (np.ones(4800, dtype=np.float32), 16000))
    assert result["mm_kwargs"].get_data()["audio_num_tokens"].tolist() == [3]
    # Any channel layout is mixed to mono before resampling: 0.3 s -> 3 tokens.
    for sr in (16000, 24000, 48000):
        mono = np.linspace(-0.1, 0.1, int(0.3 * sr), dtype=np.float32)
        for audio in (np.stack([mono, mono], axis=1), np.stack([mono, mono]), mono[None], mono.tolist()):
            result = _apply(processor, ids, (audio, sr))
            assert result["mm_kwargs"].get_data()["audio_num_tokens"].tolist() == [3], (sr, np.shape(audio))
    good = (np.ones(3200, dtype=np.float32), 24000)
    for bad_ids, audio in [(ids + [3], good), ([1], good), (ids, [])]:
        with pytest.raises(ValueError):
            _apply(processor, bad_ids, audio)
    with pytest.raises(VLLMValidationError, match="At most 1"):
        _apply(processor, ids, [good, good])
    for array in (np.empty(0), np.array([np.nan]), np.zeros(60 * 24000 + 1)):
        with pytest.raises(ValueError):
            _apply(processor, ids, (array, 24000))


@pytest.mark.parametrize("processor", [4], indirect=True)
@pytest.mark.parametrize("count", [2, 4])
def test_multiple_references(processor, count):
    audios = [(np.linspace(-0.1, 0.1, 3200 * n + 1, dtype=np.float32), 24000) for n in range(count)]
    ids = [1, 3, 2] * count + [1]
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for _ in range(2):  # expansion also works on processor-cache hits
        result = _apply(processor, ids, audios, cache)
        data = result["mm_kwargs"].get_data()
        assert data["audio_num_tokens"].tolist() == list(range(1, count + 1))
        assert data["audio_num_tokens"].dtype == torch.int64
        assert [p.length for p in result["mm_placeholders"]["audio"]] == list(range(1, count + 1))
    with pytest.raises(ValueError, match="unexpanded placeholder"):
        _apply(processor, ids + [3], audios)
    with pytest.raises(ValueError, match="unexpanded placeholder"):
        _apply(processor, [1, 3, 2], audios)
    with pytest.raises(VLLMValidationError, match="At most 4"):
        _apply(processor, [1, 3, 2] * 5, [audios[0]] * 5)


@pytest.mark.parametrize("processor", [4], indirect=True)
def test_seeded_multispeaker_processor_cache_invariance(processor):
    """Short reference rows must stay unpadded whether or not a longer clip is already cached."""
    short = (np.linspace(-0.2, 0.2, 5 * 3200, dtype=np.float32), 24000)
    long = (np.linspace(-0.3, 0.3, 29 * 3200, dtype=np.float32), 24000)
    ids_one = [1, 3, 2, 1]
    ids_two = [1, 3, 2, 1, 3, 2, 1]

    cold_cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    cold = _apply(processor, ids_two, [long, short], cold_cache, reference_seed=7)

    warm_cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    _apply(processor, ids_one, long, warm_cache, reference_seed=7)
    warm = _apply(processor, ids_two, [long, short], warm_cache, reference_seed=7)

    cold_rows = list(cold["mm_kwargs"].get_data()["input_values"])
    warm_rows = list(warm["mm_kwargs"].get_data()["input_values"])
    assert cold_rows[0].shape == (1, 29 * 3200) and warm_rows[0].shape == (1, 29 * 3200)
    assert cold_rows[1].shape == (1, 5 * 3200) and warm_rows[1].shape == (1, 5 * 3200)
    torch.testing.assert_close(cold_rows[1], warm_rows[1], atol=0, rtol=0)
