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


@hardware_test(res={"cuda": "L4"}, num_cards=1)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA replica reference copies")
def test_peer_features_share_ready_tensors_until_owner_eviction(tmp_path):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.peer_features import PeerFeatures

    left = PeerFeatures(tmp_path, 0, 2)
    right = PeerFeatures(tmp_path, 1, 2)
    key = "runtime-ref-" + "a" * 24 + "-24000"
    device = torch.device("cuda")
    source = (
        torch.ones(1, 3, device=device, dtype=torch.long),
        torch.randn(1, 192, device=device),
        torch.randn(1, 6, 80, device=device),
    )
    assert right.read(key, device) is None
    left.publish(key, source)
    left.writer.shutdown(wait=True)
    restored = right.read(key, device)
    for a, b in zip(source, restored, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert right.read("../invalid", device) is None
    left.evict(key)
    assert right.read(key, device) is None
    right.writer.shutdown(wait=True)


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


def test_runtime_pcm_wave_matches_libsndfile_and_cpu_reference(tmp_path):
    from collections import OrderedDict
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    import soundfile as sf

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.reference_dsp import read_normalized_references
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    backend = Mock(spec=BatchedToken2Wav)
    backend.speech_window = SimpleNamespace(is_cuda=True)
    holder = SimpleNamespace(
        backend=backend,
        _ref_max_seconds=1.0,
        _runtime_prompts=OrderedDict(),
        _runtime_prompt_dir=SimpleNamespace(name=str(tmp_path)),
    )
    values = torch.linspace(-1.1, 1.1, 24000, dtype=torch.float32)
    values[:8] = torch.tensor([0, 1, -1, 0.5, -0.5, 1 / 32768, -1 / 32768, 0.5 / 32768])
    digest, entry = MiniCPMO45Code2Wav._materialize_runtime_prompt(holder, values, 24000)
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


def test_peer_features_blocked_publish_gc_teardown_cleans_active_link(tmp_path, monkeypatch):
    import gc
    import sys
    import threading
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import peer_features as pf_mod

    entered = threading.Event()
    release = threading.Event()

    class StubEvent:
        def synchronize(self):
            entered.set()
            assert release.wait(timeout=5.0)

    monkeypatch.setattr(
        pf_mod.torch, "empty", lambda shape, dtype=None, pin_memory=False: torch.zeros(shape, dtype=dtype)
    )
    monkeypatch.setattr(pf_mod.torch.cuda, "current_stream", lambda _device: SimpleNamespace(record_event=StubEvent))
    monkeypatch.setattr(pf_mod, "save_file", lambda _host, path: pf_mod.Path(path).write_bytes(b"ok"))

    unraisable = []
    old_hook = sys.unraisablehook
    sys.unraisablehook = unraisable.append
    try:
        peer = pf_mod.PeerFeatures(tmp_path, 0, 2)
        peer_dir = peer.directory
        writer = peer.writer
        active_link = peer.active_link
        assert active_link.is_symlink()

        key = "runtime-ref-" + "b" * 24 + "-24000"
        source = (torch.ones(1, 3, dtype=torch.long), torch.randn(1, 4), torch.randn(1, 2, 4))
        peer.publish(key, source)
        assert entered.wait(timeout=5.0)

        # Drop the only external reference while _finish is running on the writer thread.
        del peer
        gc.collect()
        release.set()
        for thread in list(getattr(writer, "_threads", ())):
            thread.join(timeout=5.0)
        gc.collect()

        assert unraisable == []
        assert not active_link.is_symlink()
        assert not active_link.exists()
        assert not peer_dir.exists()
    finally:
        release.set()
        sys.unraisablehook = old_hook


def test_peer_features_explicit_close_via_code2wav(tmp_path):
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.peer_features import PeerFeatures
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav

    peer = PeerFeatures(tmp_path, 0, 2)
    active_link = peer.active_link
    peer_dir = peer.directory
    assert active_link.is_symlink()

    backend = SimpleNamespace(_peer_features=peer, _reference_frontend_workers=None, _cpu_prompt_pool=None)
    backend.close = lambda: BatchedToken2Wav.close(backend)
    model = SimpleNamespace(backend=backend)
    MiniCPMO45Code2Wav.close(model)

    assert not active_link.is_symlink()
    assert not peer_dir.exists()


def test_peer_features_cleanup_failures_stay_local_and_return_pending_slot(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import peer_features as pf_mod

    monkeypatch.setattr(
        pf_mod.torch, "empty", lambda shape, dtype=None, pin_memory=False: torch.zeros(shape, dtype=dtype)
    )
    monkeypatch.setattr(
        pf_mod.torch.cuda,
        "current_stream",
        lambda _device: SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None)),
    )

    fail_unlink = True
    real_unlink = pf_mod.Path.unlink

    def guarded_unlink(self, missing_ok=False):
        if fail_unlink:
            raise PermissionError("read-only peer directory")
        return real_unlink(self, missing_ok=missing_ok)

    peer = pf_mod.PeerFeatures(tmp_path, 0, 1)
    try:
        key = "runtime-ref-" + "c" * 24 + "-24000"
        source = (torch.ones(1, 3, dtype=torch.long), torch.randn(1, 4), torch.randn(1, 2, 4))

        # 1. evict() must swallow unlink PermissionError and still clear owners.
        peer.owners[key] = object()
        monkeypatch.setattr(pf_mod.Path, "unlink", guarded_unlink)
        peer.evict(key)
        assert key not in peer.owners

        # 2. _finish() must still return the pending slot even if temporary.unlink() raises.
        monkeypatch.setattr(pf_mod, "save_file", lambda _host, _path: (_ for _ in ()).throw(OSError("disk full")))
        peer.publish(key, source)
        peer.writer.submit(lambda: None).result(timeout=5.0)
        assert peer.pending == 0
        assert key not in peer.owners

        # 3. Subsequent publication succeeds once permissions and save recover.
        fail_unlink = False
        monkeypatch.setattr(pf_mod, "save_file", lambda _host, path: pf_mod.Path(path).write_bytes(b"ok"))
        peer.publish(key, source)
        peer.writer.submit(lambda: None).result(timeout=5.0)
        assert peer.pending == 0
        assert (peer.directory / key).read_bytes() == b"ok"
    finally:
        fail_unlink = False
        peer.close()


def test_peer_features_four_replica_reuse_and_eviction(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import peer_features as pf_mod
    from vllm_omni.model_executor.models.step_audio2 import step_audio2_token2wav as step_mod

    monkeypatch.setattr(
        pf_mod.torch, "empty", lambda shape, dtype=None, pin_memory=False: torch.zeros(shape, dtype=dtype)
    )
    monkeypatch.setattr(
        pf_mod.torch.cuda,
        "current_stream",
        lambda _device: SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None)),
    )
    monkeypatch.setattr(step_mod, "_h2d_async", lambda tensor, _device: tensor.clone())
    monkeypatch.setenv("VLLM_OMNI_PRIVATE_MPS_ROOT", str(tmp_path))

    replicas = []
    try:
        for replica in range(4):
            monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", str(replica))
            peer = pf_mod.PeerFeatures.for_engine(str(tmp_path), ("rev", "tf32", 10, False), 2)
            assert peer is not None
            replicas.append(peer)

        key = "runtime-ref-" + "d" * 24 + "-24000"
        source = (
            torch.ones(1, 3, dtype=torch.long),
            torch.randn(1, 4),
            torch.randn(1, 2, 4),
        )
        replicas[0].publish(key, source)
        replicas[0].writer.submit(lambda: None).result(timeout=5.0)

        for peer in replicas[1:]:
            restored = peer.read(key, torch.device("cpu"))
            assert restored is not None
            for actual, expected in zip(restored, source, strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        replicas[0].evict(key)
        for peer in replicas[1:]:
            assert peer.read(key, torch.device("cpu")) is None
    finally:
        for peer in replicas:
            peer.close()


def test_peer_features_overlapping_replica_replacement_keeps_new_link(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import peer_features as pf_mod
    from vllm_omni.model_executor.models.step_audio2 import step_audio2_token2wav as step_mod

    monkeypatch.setattr(
        pf_mod.torch, "empty", lambda shape, dtype=None, pin_memory=False: torch.zeros(shape, dtype=dtype)
    )
    monkeypatch.setattr(
        pf_mod.torch.cuda,
        "current_stream",
        lambda _device: SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None)),
    )
    monkeypatch.setattr(step_mod, "_h2d_async", lambda tensor, _device: tensor.clone())

    old_replica = pf_mod.PeerFeatures(tmp_path, 2, 2)
    new_replica = pf_mod.PeerFeatures(tmp_path, 2, 2)
    reader = pf_mod.PeerFeatures(tmp_path, 0, 2)
    try:
        assert old_replica.active_link != new_replica.active_link
        # Old worker cleans up after the replacement has already registered.
        old_replica.close()
        assert not old_replica.active_link.exists()
        assert new_replica.active_link.is_symlink()

        key = "runtime-ref-" + "e" * 24 + "-24000"
        source = (torch.ones(1, 3, dtype=torch.long), torch.randn(1, 4), torch.randn(1, 2, 4))
        new_replica.publish(key, source)
        new_replica.writer.submit(lambda: None).result(timeout=5.0)

        restored = reader.read(key, torch.device("cpu"))
        assert restored is not None
        for actual, expected in zip(restored, source, strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    finally:
        old_replica.close()
        new_replica.close()
        reader.close()


@pytest.mark.cpu
def test_peer_hit_releases_cpu_prefetch_slot_and_eviction_waits_for_active_reader():
    import threading
    from concurrent.futures import Future

    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

    backend = object.__new__(BatchedToken2Wav)
    backend.speech_window = SimpleNamespace(device=torch.device("cpu"))
    backend._prompt_features = {}
    backend._setup_cache = {}
    backend._setup_host_cache = {}
    backend._active_setups = {}
    backend._token2wav = SimpleNamespace(_prepare_prompt_cpu=lambda _wav: None)

    peer_values = (torch.ones(1, 2, dtype=torch.long), torch.zeros(1, 4), torch.zeros(1, 2, 4))
    backend._peer_features = SimpleNamespace(read=lambda _key, _device: peer_values, evict=lambda _key: None)

    # 1. 32 distinct peer hits without eviction must clear _cpu_prompt_futures so the 33rd prefetch succeeds.
    for index in range(32):
        key = (f"ref-{index}", f"/tmp/ref-{index}.wav")
        fut = Future()
        fut.set_result(("cpu",))
        backend._cpu_prompt_futures = getattr(backend, "_cpu_prompt_futures", {})
        backend._cpu_prompt_futures[key] = fut
        assert backend._load_peer_reference(key) is not None
    assert not backend._cpu_prompt_futures
    assert backend.prefetch_prompt_cpu("ref-32", "/tmp/ref-32.wav", workers=1) is True
    backend.close()

    # 2. A running extraction hit via peer cache is dropped from _cpu_prompt_futures,
    #    yet evict_prompt still waits for the active WAV reader to finish.
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_read(_wav):
        started.set()
        assert release.wait(timeout=5.0)
        finished.set()
        return ("cpu",)

    backend2 = object.__new__(BatchedToken2Wav)
    backend2.speech_window = SimpleNamespace(device=torch.device("cpu"))
    backend2._prompt_features = {}
    backend2._setup_cache = {}
    backend2._setup_host_cache = {}
    backend2._active_setups = {}
    backend2._token2wav = SimpleNamespace(_prepare_prompt_cpu=slow_read)
    backend2._peer_features = SimpleNamespace(read=lambda _key, _device: peer_values, evict=lambda _key: None)
    try:
        key = ("active-ref", "/tmp/active-ref.wav")
        assert backend2.prefetch_prompt_cpu(*key, workers=1) is True
        assert started.wait(timeout=5.0)
        assert backend2._load_peer_reference(key) is not None
        assert key not in backend2._cpu_prompt_futures
        assert key in backend2._abandoned_cpu_prompt_futures

        evicted = threading.Event()

        def run_evict():
            backend2.evict_prompt(*key)
            evicted.set()

        evict_thread = threading.Thread(target=run_evict)
        evict_thread.start()
        assert not evicted.wait(timeout=0.05)
        release.set()
        evict_thread.join(timeout=5.0)
        assert finished.is_set()
        assert evicted.is_set()
        assert not backend2._abandoned_cpu_prompt_futures
    finally:
        release.set()
        backend2.close()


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
