# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def processor(monkeypatch):
    from vllm_omni.model_executor.models.cosyvoice3 import cosyvoice3 as module
    from vllm_omni.utils.speaker_cache import SpeakerEmbeddingCache

    calls = []
    config = SimpleNamespace(allowed_special=[], sample_rate=24000)
    ctx = SimpleNamespace(get_hf_config=lambda: config, model_config=SimpleNamespace(model="model-a"))
    obj = SimpleNamespace(
        info=SimpleNamespace(ctx=ctx),
        tokenizer=None,
        feat_extractor=None,
        campplus_trt=None,
        campplus_session=None,
        _speaker_cache=SpeakerEmbeddingCache(max_bytes=1024),
        _ensure_cached_runtime_components=lambda *args: None,
    )

    def speech(audio, device):
        calls.append(audio)
        return torch.tensor([[1, 2]], dtype=torch.int32), torch.tensor([2], dtype=torch.int32)

    obj._extract_speech_token_via_s3 = speech
    monkeypatch.setattr(
        module, "extract_text_token", lambda text, *args: (torch.tensor([[ord(c) for c in text]]), len(text))
    )
    monkeypatch.setattr(module, "extract_speech_feat", lambda *args: (torch.ones(1, 4, 2), torch.tensor([4])))
    monkeypatch.setattr(module, "extract_spk_embedding", lambda *args: torch.ones(1, 2))

    def run(audio, text="target", reference="reference"):
        return module.CosyVoice3MultiModalProcessor._call_hf_processor(
            obj, text, {"audio": audio}, {"prompt_text": reference}, {}
        )

    return obj, run, calls


def test_reference_cache_reuses_audio_but_not_text_and_owns_tensors(processor):
    obj, run, calls = processor
    audio: tuple[NDArray[np.float32], int] = (np.arange(8, dtype=np.float32), 16000)
    first = run(audio)
    first["speech_feat"].zero_()
    first["speech_token"].zero_()
    second = run((audio[0].copy(), 16000), text="different", reference="changed")
    assert len(calls) == 1
    assert torch.all(second["speech_feat"] == 1)
    assert second["speech_token"].tolist() == [[1, 2]]
    assert "input_ids" not in first and "input_ids" not in second
    second["embedding"].zero_()
    assert torch.all(run(audio)["embedding"] == 1)
    assert obj._speaker_cache.stats()["hits"] == 2


@pytest.mark.parametrize("change", ["samples", "rate", "dtype", "model"])
def test_reference_cache_distinguishes_inputs(processor, change):
    obj, run, calls = processor
    wave: NDArray[np.float32 | np.float64] = np.arange(8, dtype=np.float32)
    run((wave, 16000))
    rate = 16000
    if change == "samples":
        wave[0] = 20
    elif change == "rate":
        rate = 24000
    elif change == "dtype":
        wave = wave.astype(np.float64)
    else:
        obj.info.ctx.model_config.model = "model-b"
    run((wave, rate))
    assert len(calls) == 2


def _condition_reference(obj, waveform):
    from vllm_omni.model_executor.models.cosyvoice3 import cosyvoice3 as module

    return module._audio_conditioning(
        obj,
        (waveform, 16000),
        obj.info.ctx.model_config.model,
        obj.info.ctx.get_hf_config(),
        {},
    )


def _cold_reference_burst(processor, monkeypatch, *, failure=None):
    obj, _, _ = processor
    callers = 8
    waveform: NDArray[np.float32] = np.arange(8, dtype=np.float32)
    original_get = obj._speaker_cache.get
    original_speech = obj._extract_speech_token_via_s3
    owner_started = threading.Event()
    release_owner = threading.Event()
    all_missed = threading.Event()
    lock = threading.Lock()
    misses = 0
    encoder_calls = 0

    def get(key):
        nonlocal misses
        result = original_get(key)
        if result is None:
            with lock:
                misses += 1
                if misses == callers:
                    all_missed.set()
        return result

    def speech(audio, device):
        nonlocal encoder_calls
        with lock:
            encoder_calls += 1
        owner_started.set()
        assert release_owner.wait(timeout=5)
        if failure is not None:
            raise RuntimeError(failure)
        return original_speech(audio, device)

    with monkeypatch.context() as patch:
        patch.setattr(obj._speaker_cache, "get", get)
        patch.setattr(obj, "_extract_speech_token_via_s3", speech)
        with ThreadPoolExecutor(max_workers=callers) as executor:
            futures = []
            try:
                futures.append(executor.submit(_condition_reference, SimpleNamespace(**vars(obj)), waveform.copy()))
                assert owner_started.wait(timeout=5)
                futures.extend(
                    executor.submit(_condition_reference, SimpleNamespace(**vars(obj)), waveform.copy())
                    for _ in range(callers - 1)
                )
                assert all_missed.wait(timeout=5)
            finally:
                release_owner.set()
            results = []
            for future in futures:
                error = future.exception(timeout=5)
                results.append(error if error is not None else future.result(timeout=5))
    return results, encoder_calls


def test_reference_cache_merges_cold_calls_and_returns_independent_tensors(processor, monkeypatch):
    obj, _, calls = processor
    results, encoder_calls = _cold_reference_burst(processor, monkeypatch)
    assert encoder_calls == 1
    assert len(calls) == 1
    assert len(results) == 8
    expected = {key: value.clone() for key, value in results[0].items()}
    assert expected["speech_token"].tolist() == [[1, 2]]
    for result in results:
        assert all(torch.equal(result[key], value) for key, value in expected.items())
    for value in results[1].values():
        value.zero_()
    for result in (results[0], results[2], _condition_reference(obj, np.arange(8, dtype=np.float32))):
        assert all(torch.equal(result[key], value) for key, value in expected.items())
    assert len(calls) == 1


def test_reference_cache_fans_out_failure_and_retries(processor, monkeypatch):
    obj, _, calls = processor
    results, encoder_calls = _cold_reference_burst(processor, monkeypatch, failure="reference encoding failed")
    assert encoder_calls == 1
    assert len(results) == 8
    assert all(isinstance(error, RuntimeError) and str(error) == "reference encoding failed" for error in results)
    assert obj._speaker_cache.stats()["entries"] == 0
    result = _condition_reference(obj, np.arange(8, dtype=np.float32))
    assert result["speech_token"].tolist() == [[1, 2]]
    assert len(calls) == 1


def test_reference_cache_keeps_distinct_keys_parallel(processor, monkeypatch):
    obj, _, calls = processor
    original_speech = obj._extract_speech_token_via_s3
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()

    def speech(audio, device):
        if audio[0][0] == 0:
            first_started.set()
            assert release_first.wait(timeout=5)
        else:
            second_started.set()
        return original_speech(audio, device)

    monkeypatch.setattr(obj, "_extract_speech_token_via_s3", speech)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(_condition_reference, obj, np.arange(8, dtype=np.float32))
        try:
            assert first_started.wait(timeout=5)
            second = executor.submit(_condition_reference, obj, np.arange(8, dtype=np.float32) + 20)
            assert second_started.wait(timeout=5)
        finally:
            release_first.set()
        assert first.result(timeout=5)["speech_token"].tolist() == [[1, 2]]
        assert second.result(timeout=5)["speech_token"].tolist() == [[1, 2]]
    assert len(calls) == 2


def test_stage0_reference_routing(processor, monkeypatch):
    from vllm_omni.model_executor.models.cosyvoice3 import cosyvoice3 as module

    obj, run, calls = processor
    config = obj.info.ctx.get_hf_config()
    config.cosyvoice3_stage0_reference = True
    config.target_sr = 24000
    config.qwen_pretrain_path = "test"
    config.skip_special_tokens = True
    config.version = "test"
    monkeypatch.setattr(module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(module, "_reference_tokenizer", lambda *args: None)
    for size in (961, 1919, 1920, 644 * 240):
        batch = run((np.ones(size, dtype=np.float32), 24000))
        assert set(batch) == {"reference_waveform", "speech_token_len"}
        assert batch["speech_token_len"][0].item() == size // 960
        assert batch["reference_waveform"].shape == (1, size)
    assert not calls
    for size in (960, 644 * 240 + 1):
        batch = run((np.ones(size, dtype=np.float32), 24000))
        assert set(batch) == {"speech_token", "speech_feat", "embedding", "speech_token_len"}
    assert len(calls) == 2
    obj.info.ctx.model_config.enforce_eager = True
    assert "reference_waveform" not in run((np.ones(24000, dtype=np.float32), 24000))


def test_stage0_reference_mixed_batch():
    from collections import OrderedDict

    from transformers import BatchFeature
    from vllm.multimodal.utils import group_and_batch_mm_kwargs

    from vllm_omni.model_executor.models.cosyvoice3 import cosyvoice3 as module

    proc = object.__new__(module.CosyVoice3MultiModalProcessor)

    def item(n, raw):
        data = BatchFeature({"speech_token_len": torch.tensor([[n]])})
        if raw:
            data["reference_waveform"] = torch.ones(1, n * 960)
        else:
            data.update(
                speech_token=torch.full((1, n), n),
                speech_feat=torch.full((1, 2 * n, 80), n),
                embedding=torch.full((1, 192), n),
            )
        fields = proc._get_mm_fields_config(data, {})
        return "audio", module.MultiModalKwargsItems.from_hf_inputs(data, fields)["audio"][0]

    def encode(waves):
        lengths = [w.numel() // 960 for w in waves]
        return (
            [torch.full((n,), n) for n in lengths],
            [torch.full((2 * n, 80), n) for n in lengths],
            [torch.full((192,), n) for n in lengths],
        )

    owner = SimpleNamespace(
        model_stage="cosyvoice3_talker",
        model=SimpleNamespace(speech_embedding=torch.nn.Embedding(32, 4)),
        _reference_encoder=SimpleNamespace(run=encode),
        _mrv2_encoded_conditioning=OrderedDict(),
        _split_prompt_conditioning=module.CosyVoice3Model._split_prompt_conditioning,
    )
    owner._encode_references = module.CosyVoice3Model._encode_references.__get__(owner)
    items = [item(10, True), item(20, True), item(7, False), item(8, True)]
    embeddings = []
    sizes = []
    for _, size, kwargs in group_and_batch_mm_kwargs(items, device=torch.device("cpu")):
        sizes.append(size)
        embeddings.extend(module.CosyVoice3Model.embed_multimodal(owner, **kwargs))
    assert sizes == [2, 1, 1]
    for speech, n in zip(embeddings, [10, 20, 7, 8], strict=True):
        tokens, feat, speaker, length = owner._mrv2_encoded_conditioning[speech.data_ptr()]
        assert speech.shape == (n, 4)
        assert tokens[0, 0] == feat[0, 0, 0] == speaker[0, 0] == length.item() == n


def test_stage0_reference_default_and_opt_out(monkeypatch):
    from vllm_omni.model_executor.models.cosyvoice3 import cosyvoice3 as module
    from vllm_omni.transformers_utils.configs.cosyvoice3 import CosyVoice3Config

    monkeypatch.setattr(module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))
    wave = np.zeros(24000, dtype=np.float32)
    assert module.can_batch_reference(CosyVoice3Config(), SimpleNamespace(), wave, 24000)
    legacy = CosyVoice3Config(cosyvoice3_stage0_reference=False)
    assert not module.can_batch_reference(legacy, SimpleNamespace(), wave, 24000)
    with pytest.raises(ValueError, match="cosyvoice3_stage0_reference"):
        CosyVoice3Config(cosyvoice3_stage0_reference="false")


@pytest.mark.parametrize("use_cache", [False, True])
def test_reference_mm_cache_keeps_request_text(monkeypatch, use_cache):
    from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
    from vllm.multimodal.processing.context import TimingContext

    from vllm_omni.model_executor.models.cosyvoice3 import cosyvoice3 as module
    from vllm_omni.transformers_utils.configs.cosyvoice3 import CosyVoice3Config

    cfg = CosyVoice3Config()
    mm = SimpleNamespace(mm_processor_cache_gb=1, mm_hasher_algorithm="blake3")
    model = SimpleNamespace(model="cosy", get_multimodal_config=lambda: mm)
    ctx = SimpleNamespace(model_config=model, get_hf_config=lambda: cfg, get_mm_config=lambda: mm)
    parser = module.MultiModalDataParser(target_sr=24000)
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids)))
    proc = object.__new__(module.CosyVoice3MultiModalProcessor)
    proc.info = SimpleNamespace(
        ctx=ctx,
        model_id=model.model,
        get_tokenizer=lambda: tokenizer,
        parse_mm_data=lambda data, **kw: parser.parse_mm_data(data),
    )
    proc.data_parser = parser
    monkeypatch.setattr(module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(module, "_reference_tokenizer", lambda *args: None)
    tokenized = []

    def tokenize(text, *args):
        tokenized.append(text)
        return torch.tensor([list(map(ord, text))]), len(text)

    monkeypatch.setattr(module, "extract_text_token", tokenize)
    cache = MultiModalProcessorOnlyCache(model) if use_cache else None

    def process(target, reference, value=0, rate=24000):
        wave = np.full(24000, value, dtype=np.float32)
        inputs = module.ProcessorInputs(
            list(map(ord, target)),
            parser.parse_mm_data({"audio": (wave, 24000)}),
            hf_processor_mm_kwargs={"prompt_text": reference, "sample_rate": rate},
            cache=cache,
        )
        tokenized.clear()
        out = proc.apply(inputs, TimingContext())
        assert tokenized == [target, reference]
        assert out["mm_placeholders"]["audio"][0].length == 27  # 25 S3 tokens + SOS + task
        assert out["prompt_token_ids"][27:] == list(map(ord, reference + target))
        return out["mm_hashes"]["audio"][0]

    key = process("hello", "ref")
    assert process("bye", "ref") == key
    assert process("hello", "new reference") == key
    assert process("hello", "ref", value=1) != key
    assert process("hello", "ref", rate=16000) != key


@pytest.mark.parametrize("stage0", [False, True])
def test_reference_field_devices(stage0):
    from transformers import BatchFeature

    from vllm_omni.model_executor.models.cosyvoice3 import cosyvoice3 as module

    inputs = BatchFeature({"speech_token_len": torch.tensor([[24], [25]], dtype=torch.int32)})
    if stage0:
        inputs["reference_waveform"] = torch.zeros(2, 24000)
    else:
        inputs.update(
            speech_token=torch.zeros(2, 25, dtype=torch.int32),
            speech_feat=torch.zeros(2, 50, 80),
            embedding=torch.zeros(2, 192),
        )
    proc = object.__new__(module.CosyVoice3MultiModalProcessor)
    fields = proc._get_mm_fields_config(inputs, {})
    items = module.MultiModalKwargsItems.from_hf_inputs(inputs, fields)["audio"]
    # Use meta as the runner target to exercise device routing on CPU-only hosts.
    for key in inputs:
        elems = [item[key] for item in items]
        batch = elems[0].field.reduce_data(elems, device=torch.device("meta"))
        assert batch.device.type == ("cpu" if key in {"speech_token_len", "reference_waveform"} else "meta")
        if key == "speech_token_len":
            assert batch.tolist() == [[24], [25]]
