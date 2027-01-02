# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from s3tokenizer.model import ModelConfig as S3ModelConfig
from s3tokenizer.model_v2 import S3TokenizerV2
from vllm.config import ModelConfig, VllmConfig

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.cosyvoice3.speaker_embedding_torch import CampplusTorch
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_audio_graph import S3CudaGraph, SpeakerCudaGraph

pytestmark = [pytest.mark.core_model]


class _Speaker(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=1)


def _config():
    config = VllmConfig()
    config.model_config = ModelConfig.__new__(ModelConfig)
    config.model_config.multimodal_config = None
    return config


@pytest.mark.cpu
def test_cpu_fallback_does_not_mutate_shared_model_or_config():
    speaker = CampplusTorch(_Speaker(), "cpu")
    config = _config()
    wrapper = SpeakerCudaGraph(speaker, config)
    feat = torch.randn(17, 80, dtype=torch.bfloat16)
    assert torch.equal(wrapper(feat), speaker(feat))
    assert config.model_config.multimodal_config is None
    assert wrapper.graph.vllm_config.model_config.multimodal_config is not None
    assert not wrapper.graph.graphs
    assert wrapper.speaker is speaker


@pytest.mark.cpu
def test_facade_preserves_non_torch_speaker():
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import MiniCPMO45Token2wav

    facade = MiniCPMO45Token2wav.__new__(MiniCPMO45Token2wav)
    facade._core = SimpleNamespace(_spk_model=object())
    speaker = facade._core._spk_model
    assert facade.enable_speaker_cuda_graph(_config()) is False
    assert facade._core._spk_model is speaker


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_replay_ownership_shape_capacity_and_precision_fallback():
    speaker = CampplusTorch(_Speaker(), "cuda:0")
    wrapper = SpeakerCudaGraph(speaker, _config(), max_graphs=1)
    feat = torch.randn(17, 80, device="cuda")
    wrapper(feat)
    retained = wrapper(feat)
    expected = speaker(feat).clone()
    feat.add_(3)
    assert torch.equal(wrapper(feat), speaker(feat))
    assert torch.equal(retained, expected)
    assert len(wrapper.graph.graphs) == 1
    other = torch.randn(19, 80, device="cuda")
    assert torch.equal(wrapper(other), speaker(other))
    assert len(wrapper.graph.graphs) == 1
    hits = wrapper.graph.get_cumulative_stats()["graph_hits"]
    original = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = not original
        assert torch.equal(wrapper(feat), speaker(feat))
        assert wrapper.graph.get_cumulative_stats()["graph_hits"] == hits
    finally:
        torch.backends.cudnn.allow_tf32 = original
    assert torch.equal(wrapper(feat), speaker(feat))
    assert wrapper.graph.get_cumulative_stats()["graph_hits"] == hits + 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(wrapper(feat), speaker(feat))
    assert wrapper.graph.get_cumulative_stats()["graph_hits"] == hits + 1


def _tokenizer(device):
    torch.manual_seed(17)
    config = S3ModelConfig(n_audio_state=64, n_audio_head=1, n_audio_layer=1, use_sdpa=True)
    tokenizer = S3TokenizerV2("speech_tokenizer_v2_25hz", config).to(device).eval()
    tokenizer.encoder.freqs_cis = tokenizer.encoder.freqs_cis.to(device)
    return tokenizer


def _reference(tokenizer, mels, lengths):
    hidden, lengths = tokenizer.encoder(mels, lengths)
    return tokenizer.quantizer.encode(hidden), lengths


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA graphs")
@torch.inference_mode()
def test_joint_reference_graph_replays_owned_tokens_speaker_and_prompt():
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_audio_graph import NormalizedReferenceCudaGraph
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import reference_dsp_waveforms

    device = torch.device("cuda:0")
    cfg = _config()
    speaker = SpeakerCudaGraph(CampplusTorch(_Speaker(), device), cfg)
    tokenizer = S3CudaGraph(_tokenizer(device), cfg)
    combined = NormalizedReferenceCudaGraph(tokenizer, speaker, 24000, 2)
    assert combined.accepts(2, 24000)
    assert not combined.accepts(2, 12000) and not combined.accepts(3, 24000)
    wave = torch.randn(2, 24000, device=device)
    saved = []
    for offset in (0, 70, 130):
        samples = wave.roll(offset, dims=1)
        mel, lengths, fbank, prompt = reference_dsp_waveforms(samples)
        codes, _ = tokenizer(mel, lengths)
        embedding = speaker.encode_batch(fbank)
        other = torch.cuda.Stream(device=device)
        other.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(other):
            got = combined(samples)
        torch.cuda.current_stream(device).wait_stream(other)
        saved.append((got, (codes.clone(), embedding.clone(), prompt.clone())))
    assert combined.graph.get_cumulative_stats()["graph_hits"] >= 1
    assert combined.graph.get_cumulative_stats()["num_graphs"] == 1
    for got, expected in saved:
        for actual, reference in zip(got, expected, strict=True):
            torch.testing.assert_close(actual, reference)


@pytest.mark.cpu
@pytest.mark.parametrize("core_device", ["cpu", "cuda"])
def test_facade_preserves_cpu_tokenizer(core_device, mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import MiniCPMO45Token2wav

    tokenizer = torch.nn.Linear(1, 1, device="cpu")
    facade = MiniCPMO45Token2wav.__new__(MiniCPMO45Token2wav)
    facade._core = mocker.Mock(device=torch.device(core_device), audio_tokenizer=tokenizer, _s3_cuda_graph=None)
    assert facade.enable_s3_cuda_graph(_config()) is False
    assert facade._core.audio_tokenizer is tokenizer
    assert facade._core._s3_cuda_graph is None


@pytest.mark.cpu
@pytest.mark.parametrize("frames", [59, 60, 61, 600])
@torch.inference_mode()
def test_cpu_fallback_preserves_tokens_and_lengths(frames):
    tokenizer = _tokenizer("cpu")
    config = _config()
    wrapper = S3CudaGraph(tokenizer, config)
    mels = torch.randn(2, 128, frames)
    lengths = torch.tensor([frames, frames - 11], dtype=torch.int32)
    actual = wrapper(mels, lengths)
    expected = _reference(tokenizer, mels, lengths)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)
        assert value.dtype == reference.dtype
    assert config.model_config.multimodal_config is None
    assert not wrapper.graph.graphs


@pytest.mark.cpu
def test_rejects_unknown_encoder():
    tokenizer = _tokenizer("cpu")
    tokenizer.encoder = torch.nn.Identity()
    with pytest.raises(ValueError, match="AudioEncoderV2"):
        S3CudaGraph(tokenizer, _config())


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_replay_keeps_reference_tokens_owned_and_respects_shape_cap():
    tokenizer = _tokenizer("cuda")
    wrapper = S3CudaGraph(tokenizer, _config(), max_graphs=1)
    lengths = torch.tensor([60], dtype=torch.int32, device="cuda")
    mels = torch.randn(1, 128, 60, device="cuda")
    expected = _reference(tokenizer, mels, lengths)
    wrapper(mels, lengths)
    retained = wrapper(mels, lengths)
    mels.add_(1)
    for actual, reference in zip(wrapper(mels, lengths), _reference(tokenizer, mels, lengths), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for actual, reference in zip(retained, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert len(wrapper.graph.graphs) == 1
    other = torch.randn(1, 128, 61, device="cuda")
    other_lengths = lengths + 1
    for actual, reference in zip(
        wrapper(other, other_lengths), _reference(tokenizer, other, other_lengths), strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert len(wrapper.graph.graphs) == 1
    hits = wrapper.graph.get_cumulative_stats()["graph_hits"]
    original = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = not original
        for actual, reference in zip(wrapper(mels, lengths), _reference(tokenizer, mels, lengths), strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        assert wrapper.graph.get_cumulative_stats()["graph_hits"] == hits
    finally:
        torch.backends.cudnn.allow_tf32 = original


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA reference DSP")
def test_normalized_cuda_reference_frontend_matches_cpu_for_each_utterance(tmp_path):
    import soundfile as sf

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import (
        read_normalized_references,
        reference_dsp_24k,
    )
    from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import StepAudio2Token2WavCore

    keys = []
    signal = torch.randn(24011, generator=torch.Generator().manual_seed(193)) * 0.15
    for i, wave in enumerate((signal, signal * 0.001, torch.zeros_like(signal))):
        path = str(tmp_path / f"voice-{i}.wav")
        sf.write(path, wave.numpy(), 24000, subtype="PCM_16")
        keys.append((f"runtime-ref-{i:024x}-24000", path))
    assert read_normalized_references([("external", keys[0][1])]) is None
    with torch.inference_mode():
        mel, lengths, speaker, prompt = reference_dsp_24k(read_normalized_references(keys), torch.device("cuda"))
    for row, (_, path) in enumerate(keys):
        cpu_mel, cpu_lengths, cpu_speaker, cpu_prompt = StepAudio2Token2WavCore._prepare_prompt_cpu(path)
        torch.testing.assert_close(lengths[row].cpu(), cpu_lengths[0])
        torch.testing.assert_close(mel[row].cpu(), cpu_mel[0], rtol=1e-4, atol=2e-4)
        torch.testing.assert_close(speaker[row].cpu(), cpu_speaker, rtol=1e-4, atol=0.002)
        torch.testing.assert_close(prompt[row].cpu(), cpu_prompt, rtol=2e-4, atol=0.002)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("frames", "rate", "channels", "subtype"),
    [
        (1919, 24000, 1, "PCM_16"),
        (720001, 24000, 1, "PCM_16"),
        (1920, 16000, 1, "PCM_16"),
        (1920, 24000, 2, "PCM_16"),
        (1920, 24000, 1, "PCM_24"),
        (1920, 24000, 1, "ULAW"),
    ],
)
def test_normalized_reference_rejects_incompatible_wav(tmp_path, frames, rate, channels, subtype):
    import numpy as np
    import soundfile as sf

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import read_normalized_reference

    path = tmp_path / "reference.wav"
    sf.write(path, np.zeros((frames, channels), dtype=np.int16), rate, subtype=subtype)
    assert read_normalized_reference("runtime-ref-invalid", str(path)) is None


@pytest.mark.cpu
def test_normalized_reference_rejects_corrupt_or_truncated_wav(tmp_path):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import read_normalized_reference
    from vllm_omni.utils.pcm_wave import mono_pcm16_header

    path = tmp_path / "damaged.wav"
    path.write_bytes(b"invalid WAV header")
    assert read_normalized_reference("runtime-ref-bad", str(path)) is None
    path.write_bytes(mono_pcm16_header(24000, 1921 * 2) + bytes(1920 * 2))
    assert read_normalized_reference("runtime-ref-short", str(path)) is None


@pytest.mark.cpu
def test_normalized_reference_scaling_and_grouping(tmp_path):
    import numpy as np
    import soundfile as sf

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import (
        read_normalized_reference,
        read_normalized_references,
    )

    first = ("runtime-ref-first", str(tmp_path / "first.wav"))
    second = ("runtime-ref-second", str(tmp_path / "second.wav"))
    samples = np.zeros(1920, dtype=np.int16)
    samples[:5] = [-32768, -1, 0, 1, 32767]
    sf.write(first[1], samples, 24000, subtype="PCM_16")
    sf.write(second[1], samples[::-1], 24000, subtype="PCM_16")
    assert read_normalized_reference("external", first[1]) is None
    assert read_normalized_references([first, ("external", second[1])]) is None

    expected = torch.from_numpy(samples).float() / 32768
    torch.testing.assert_close(read_normalized_reference(*first), expected, rtol=0, atol=0)
    group = read_normalized_references([first, second])
    assert group is not None
    torch.testing.assert_close(group, [expected, expected.flip(0)], rtol=0, atol=0)

    sf.write(second[1], np.zeros(720000, dtype=np.int16), 24000, subtype="PCM_16")
    longest = read_normalized_reference(*second)
    assert longest is not None and longest.numel() == 720000
    assert read_normalized_references([first, second]) is None


@pytest.mark.cpu
def test_runtime_pcm_wave_matches_libsndfile_and_cpu_reference(tmp_path):
    from collections import OrderedDict
    from hashlib import sha256
    from unittest.mock import Mock

    import numpy as np
    import soundfile as sf

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import read_normalized_references
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    backend = Mock(spec=BatchedToken2Wav)
    backend.speech_window = SimpleNamespace(device=torch.device("cuda"))
    holder = MiniCPMO45Code2Wav.__new__(MiniCPMO45Code2Wav)
    torch.nn.Module.__init__(holder)
    holder.backend = backend
    holder._ref_max_seconds = 1.0
    holder._runtime_prompts = OrderedDict()
    holder._runtime_prompt_dir = SimpleNamespace(name=str(tmp_path))
    values = torch.linspace(-1.1, 1.1, 24000, dtype=torch.float32)
    values[:8] = torch.tensor([0, 1, -1, 0.5, -0.5, 1 / 32768, -1 / 32768, 0.5 / 32768])
    digest, entry = holder._materialize_runtime_prompt(values, 24000)
    assert digest == sha256(values.numpy().tobytes() + b"24000").hexdigest()
    expected = tmp_path / "expected.wav"
    sf.write(expected, values.numpy(), 24000, format="WAV")
    with open(entry.path, "rb") as actual:
        assert actual.read() == expected.read_bytes()
    samples, _ = sf.read(expected, dtype="float32")
    (result,) = read_normalized_references([(entry.cache_id, entry.path)])
    np.testing.assert_array_equal(result.numpy(), samples)
    sf.write(expected, samples, 16000, format="WAV")
    assert read_normalized_references([(entry.cache_id, str(expected))]) is None


@pytest.mark.cpu
def test_code2wav_close_shuts_down_reference_pools(mocker):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    frontend_pool = mocker.Mock()
    cpu_pool = mocker.Mock()
    backend = SimpleNamespace(_reference_frontend_workers=frontend_pool, _cpu_prompt_pool=cpu_pool)
    backend.close = lambda: BatchedToken2Wav.close(backend)
    MiniCPMO45Code2Wav.close(SimpleNamespace(backend=backend))
    frontend_pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    cpu_pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
    assert backend._reference_frontend_workers is None
    assert backend._cpu_prompt_pool is None


@pytest.mark.cpu
def test_batch_retries_an_unavailable_prefetched_reference(mocker):
    from concurrent.futures import Future

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    backend = object.__new__(BatchedToken2Wav)
    keys = [("a", "first.wav"), ("b", "second.wav")]
    small = (torch.zeros(1, 8),) * 4
    large = (torch.zeros(1, 16),) * 4
    backend.speech_window = SimpleNamespace(device=torch.device("cuda"))
    backend._prompt_features = {}
    backend._cpu_prompt_futures = {key: Future() for key in keys}
    backend._cpu_prompt_futures[keys[0]].set_result(None)
    backend._cpu_prompt_futures[keys[1]].set_result(large)
    core = mocker.Mock(_s3_cuda_graph=object(), _spk_model=mocker.Mock(spec=SpeakerCudaGraph))
    core._prepare_prompt_cpu.return_value = small
    core._prepare_prompt.return_value = (small[0], None, small[0], small[0])
    backend._token2wav = SimpleNamespace(_core=core)
    mocker.patch.object(BatchedToken2Wav, "_prepare_normalized_cuda_references", return_value=False)
    backend.prepare_prompt_batch(keys, 2)
    core._prepare_prompt_cpu.assert_called_once_with("first.wav")
    assert set(backend._prompt_features) == set(keys)
    assert core._prepare_prompt.call_args_list[1].kwargs["cpu_features"] is large
    backend._reference_frontend_workers.shutdown()


@pytest.mark.cpu
@pytest.mark.parametrize("eligible", [True, False])
def test_single_runtime_reference_uses_warmed_frontend_or_original_extractor(mocker, eligible):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    backend = object.__new__(BatchedToken2Wav)
    backend.speech_window = torch.zeros(1)
    backend._normalized_reference_graph = object()
    backend._prompt_features = {}
    backend._token2wav = mocker.Mock()
    value = torch.tensor([1])
    backend._token2wav._prepare_prompt.return_value = (value, None, value, value)
    key = ("runtime-ref-example", "file.wav")

    def fetch(keys):
        assert keys == [key] and torch.get_default_dtype() == torch.float32
        if eligible:
            backend._store_reference(key, value, value, value)
        return eligible

    staged = mocker.patch.object(BatchedToken2Wav, "_prepare_normalized_cuda_references", side_effect=fetch)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        output = backend.prepare_prompt(*key)
        assert backend.prepare_prompt(*key) is output
        assert torch.get_default_dtype() == torch.bfloat16
    finally:
        torch.set_default_dtype(previous)
    staged.assert_called_once()
    assert backend._token2wav._prepare_prompt.call_count == int(not eligible)


@pytest.mark.cpu
@pytest.mark.parametrize(("hip", "max_rows", "expected"), [(None, 1, [1]), (None, 4, [1, 4]), ("test-rocm", 4, [])])
def test_warm_reference_tokenizer_submits_distinct_shapes_on_feature_stream(mocker, hip, max_rows, expected):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import reference_dsp
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    mocker.patch.object(torch.version, "hip", hip)
    device = torch.device("cuda")
    feature_stream = object()
    tokenizer = mocker.Mock()
    tokenizer.graph.min_capture_calls = 2
    tokenizer.submit.return_value = (None, None, feature_stream)
    core = SimpleNamespace(_s3_cuda_graph=tokenizer, _spk_model=mocker.Mock(spec=SpeakerCudaGraph))
    backend = SimpleNamespace(speech_window=SimpleNamespace(device=device), _token2wav=SimpleNamespace(_core=core))
    caller = mocker.patch.object(torch.cuda, "current_stream").return_value
    shapes = []

    def extract(waves, target):
        assert target == device and all(wave.shape == (144000,) and wave.device.type == "cpu" for wave in waves)
        shapes.append(len(waves))
        return len(waves), len(waves), None, None

    mocker.patch.object(reference_dsp, "reference_dsp_24k", side_effect=extract)
    BatchedToken2Wav.warm_reference_tokenizer(backend, samples=144000, max_rows=max_rows)
    assert shapes == expected
    assert tokenizer.submit.call_args_list == [mocker.call(n, n) for n in expected for _ in range(2)]
    assert caller.wait_stream.call_args_list == [mocker.call(feature_stream)] * (len(expected) * 2)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@torch.inference_mode()
def test_fp16_reference_encoders_keep_quantizer_and_shared_speaker_in_float32():
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_audio_graph import NormalizedReferenceCudaGraph
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import reference_dsp_waveforms

    config = _config()
    config.model_config.stage_connector_config = {"extra": {"token2wav_cuda_fp16_reference_encoders": True}}
    speaker = CampplusTorch(torch.nn.Sequential(torch.nn.Linear(80, 16), _Speaker()), "cuda")
    speaker_graph = SpeakerCudaGraph(speaker, config)
    features = torch.randn(2, 20, 80, device="cuda")
    encoded = speaker_graph.encode_batch(features)
    assert next(speaker.model.parameters()).dtype == torch.float32
    assert encoded.dtype == torch.float32
    torch.testing.assert_close(encoded, speaker_graph.fp16_encoder(features.half()).float())

    tokenizer = _tokenizer("cuda")
    s3 = S3CudaGraph(tokenizer, config)
    mels = torch.randn(2, 128, 60, device="cuda")
    lengths = torch.tensor([60, 52], dtype=torch.int32, device="cuda")
    hidden, expected_lengths = s3.fp16_encoder(mels.half(), lengths)
    codes, actual_lengths = s3(mels, lengths)
    assert next(tokenizer.encoder.parameters()).dtype == next(tokenizer.quantizer.parameters()).dtype == torch.float32
    torch.testing.assert_close(codes, tokenizer.quantizer.encode(hidden.float()), atol=0, rtol=0)
    torch.testing.assert_close(actual_lengths, expected_lengths, atol=0, rtol=0)

    joint = NormalizedReferenceCudaGraph(s3, speaker_graph, 24000, 2)
    waves = torch.randn(2, 24000, device="cuda")
    mel, length, fbank, prompt = reference_dsp_waveforms(waves)
    expected_codes, _ = s3(mel, length)
    expected_voice = speaker_graph.encode_batch(fbank)
    for _ in range(joint.graph.min_capture_calls + 1):
        actual_codes, actual_voice, actual_prompt = joint(waves)
    assert joint.graph.get_cumulative_stats()["graph_hits"]
    torch.testing.assert_close(actual_codes, expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(actual_voice, expected_voice)
    torch.testing.assert_close(actual_prompt, prompt)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA reference DSP")
@torch.inference_mode()
def test_cold_bfloat16_startup_replays_first_singleton_reference(tmp_path):
    import soundfile as sf
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import _reference_constants
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    device = torch.device("cuda:0")
    cfg = _config()
    core = SimpleNamespace(
        _s3_cuda_graph=S3CudaGraph(_tokenizer(device), cfg),
        _spk_model=SpeakerCudaGraph(CampplusTorch(_Speaker(), device), cfg),
        flow=SimpleNamespace(up_rate=2),
    )
    backend = object.__new__(BatchedToken2Wav)
    backend.speech_window = torch.zeros(1, device=device)
    backend._token2wav = SimpleNamespace(_core=core)
    backend._prompt_features = {}
    backend._capture_reference_frontend = True
    path = tmp_path / "reference.wav"
    sf.write(path, torch.linspace(-0.5, 0.5, 24000).numpy(), 24000, subtype="PCM_16")
    _reference_constants.cache_clear()
    with set_default_torch_dtype(torch.bfloat16):
        backend.warm_reference_tokenizer(samples=24000, max_rows=1)
        graph = backend._normalized_reference_graph.graph
        before = graph.get_cumulative_stats()
        assert before["num_graphs"] == 1
        prompt = backend.prepare_prompt("runtime-ref-singleton", str(path))
        assert graph.get_cumulative_stats()["graph_hits"] == before["graph_hits"] + 1
        assert prompt.mels.dtype == prompt.speaker_embedding.dtype == torch.float32
        assert prompt.speech_tokens.numel() > 0
        assert torch.get_default_dtype() == torch.bfloat16
