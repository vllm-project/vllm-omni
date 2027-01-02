# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from multiprocessing.context import BaseContext
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from tests.helpers import media

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

FAKE_WHISPER_DEVICE = "fake_device:0"


def _assert_hf_whisper_loader_uses_parent_device_without_omni() -> None:
    """Ensure that the spawned child process doesn't need to import omni (HF path)."""
    with (
        patch("transformers.WhisperProcessor.from_pretrained"),
        patch("transformers.WhisperForConditionalGeneration.from_pretrained") as load_model,
        patch.object(media.torch, "get_device_module") as get_device_module,
    ):
        media._get_hf_whisper_model("openai/whisper-large-v3-turbo")

    # Ensure we passed the patched fake device through properly
    get_device_module.return_value.set_device.assert_called_once_with(FAKE_WHISPER_DEVICE)
    load_model.return_value.to.assert_called_once_with(FAKE_WHISPER_DEVICE)

    # Ensure that nothing from Omni is imported, since this is slow
    omni_modules = sorted(name for name in sys.modules if name.partition(".")[0] == "vllm_omni")
    assert not omni_modules, "spawned worker imports vllm_omni modules"


def _assert_whisper_worker_uses_parent_device_without_omni() -> None:
    """Ensure that the spawned child process doesn't need to import omni (whisper path)."""
    activated_devices: list[str] = []
    # Fake device module, which we will patch to torch to keep things device agnostic
    device_module = SimpleNamespace(
        set_device=activated_devices.append,
        memory_reserved=lambda index: 2 * 1024**3 if index == 0 else 0,
    )

    # Define a fake model into the Whisper package to keep this small and atomic
    class FakeModel:
        def transcribe(self, *_args, **_kwargs):
            return {"text": "London"}

    whisper_module = ModuleType("whisper")
    setattr(whisper_module, "load_model", lambda _size, device=None: FakeModel())

    # Run the fake transcription and ensure we see the right patched info
    # Note that we also patch the serialize download util to avoid touching the real disk lock
    with (
        patch.object(media.torch, "get_device_module", return_value=device_module),
        patch.object(media, "_serialize_whisper_model_download", return_value=nullcontext()),
        patch.dict(sys.modules, {"whisper": whisper_module}),
    ):
        result = media._whisper_transcribe_in_current_process("unused.wav")
    assert result == ("London", FAKE_WHISPER_DEVICE, 2.0)
    assert activated_devices == [FAKE_WHISPER_DEVICE]

    # Ensure that nothing from Omni is imported, since this is slow
    omni_modules = sorted(name for name in sys.modules if name.partition(".")[0] == "vllm_omni")
    assert not omni_modules, "spawned worker imports vllm_omni modules"


def test_preprocess_text_normalizes_spoken_kilohertz():
    expected = "This response should be encoded as eight kilohertz audio."
    transcript = "This response should be encoded as 8 kHz audio."

    assert media.preprocess_text(expected) == media.preprocess_text(transcript)
    assert media.cosine_similarity_text(expected, transcript) == pytest.approx(1.0)


def _stub_transcribe(monkeypatch) -> dict:
    """Capture the kwargs the helper hands to whisper, with no model and no device."""
    captured: dict = {}

    class FakeModel:
        def transcribe(self, path, **kwargs):
            captured.update(kwargs)
            return {"text": "London"}

    monkeypatch.setitem(
        sys.modules,
        "whisper",
        SimpleNamespace(load_model=lambda size, device=None: FakeModel()),
    )
    # The worker doesn't do any probing, and just sets the device, so it should not import omni
    monkeypatch.setitem(sys.modules, "vllm_omni", None)
    monkeypatch.setattr(media, "_serialize_whisper_model_download", lambda _model_size: nullcontext())
    return captured


def test_transcribe_forwards_requested_language(monkeypatch):
    captured = _stub_transcribe(monkeypatch)

    media._whisper_transcribe_in_current_process("/tmp/does-not-matter.wav", "small", language="en")

    assert captured["language"] == "en"


def test_transcribe_defaults_to_auto_language(monkeypatch):
    # Auto-detect must stay the default: forcing a language globally would break
    # the non-English audio tests (e.g. the Chinese Qwen3-Omni prompts).
    captured = _stub_transcribe(monkeypatch)

    media._whisper_transcribe_in_current_process("/tmp/does-not-matter.wav", "small")

    assert captured.get("language") is None
    assert captured["temperature"] == 0.0


def test_transcribe_uses_seeded_temperature_fallback_when_requested(monkeypatch):
    captured = _stub_transcribe(monkeypatch)
    seeds: list[int] = []
    monkeypatch.setattr(media.torch, "manual_seed", seeds.append)

    media._whisper_transcribe_in_current_process(
        "/tmp/does-not-matter.wav",
        "small",
        language="en",
        temperature_fallback=True,
    )

    assert media.WHISPER_TEMPERATURE_FALLBACK == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert captured["temperature"] == media.WHISPER_TEMPERATURE_FALLBACK
    assert captured["language"] == "en"
    assert captured["word_timestamps"] is True
    assert captured["condition_on_previous_text"] is False
    assert media.WHISPER_TEMPERATURE_FALLBACK_SEED == 0
    assert seeds == [media.WHISPER_TEMPERATURE_FALLBACK_SEED]


class _FakeExecutor:
    """Stand-in for ProcessPoolExecutor recording what was submitted and shut down."""

    def __init__(self, outcomes=()):
        self._outcomes = list(outcomes)
        self.init_kwargs: dict[str, object] = {}
        self.submitted: list[tuple] = []
        self.shutdown_calls = 0

    def submit(self, fn, *args):
        self.submitted.append((fn, args))
        outcome = self._outcomes.pop(0) if self._outcomes else ("London", "cpu")

        def _result():
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        return SimpleNamespace(result=_result)

    def shutdown(self, wait=True):
        self.shutdown_calls += 1


def _patch_executors(monkeypatch, outcomes_per_executor=()) -> list[_FakeExecutor]:
    """Replace the pool constructor and hand back the fakes it produces, in creation order."""
    created: list[_FakeExecutor] = []

    def factory(*args, **kwargs):
        index = len(created)
        outcomes = outcomes_per_executor[index] if index < len(outcomes_per_executor) else ()
        executor = _FakeExecutor(outcomes)
        executor.init_kwargs = kwargs
        created.append(executor)
        return executor

    monkeypatch.setattr(media.concurrent.futures, "ProcessPoolExecutor", factory)
    monkeypatch.setattr(media, "_select_whisper_device", lambda: FAKE_WHISPER_DEVICE)
    return created


@pytest.fixture(autouse=True)
def _reset_transcriber_singletons():
    """The worker and its model cache are module-level state; do not leak them across tests."""
    media.release_audio_transcriber()
    media._WHISPER_MODELS.clear()
    media._WHISPER_LOADED_DEVICE = "cpu"
    media._TRANSCRIBER_RESERVED_GIB = 0.0
    yield
    media.release_audio_transcriber()
    media._WHISPER_MODELS.clear()
    media._WHISPER_LOADED_DEVICE = "cpu"
    media._TRANSCRIBER_RESERVED_GIB = 0.0


@pytest.mark.parametrize(
    ("free_memory_by_device", "expected_device", "expected_probe_order"),
    [
        ([media._MIN_FREE_VRAM], "cuda:0", [0]),
        ([media._MIN_FREE_VRAM] * 3, "cuda:2", [2]),
        ([8 * 1024**3, 20 * 1024**3, 24 * 1024**3], "cuda:2", [2]),
        ([media._MIN_FREE_VRAM - 1], "cpu", [0]),
        ([20 * 1024**3, 8 * 1024**3], "cuda:0", [1, 0]),
        ([8 * 1024**3, 12 * 1024**3], "cpu", [1, 0]),
    ],
)
def test_select_whisper_device_by_available_memory(
    monkeypatch, free_memory_by_device, expected_device, expected_probe_order
):
    probed_devices = []

    def get_free_memory(device):
        index = int(device.rsplit(":", 1)[1])
        probed_devices.append(index)
        return free_memory_by_device[index]

    platform = SimpleNamespace(
        is_available=lambda: True,
        get_device_count=lambda: len(free_memory_by_device),
        get_torch_device=lambda index: f"cuda:{index}",
        get_free_memory=get_free_memory,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.platforms",
        SimpleNamespace(current_omni_platform=platform),
    )

    assert media._select_whisper_device() == expected_device
    assert probed_devices == expected_probe_order


def test_bytes_entrypoint_forwards_language_to_subprocess(monkeypatch, tmp_path):
    """Cover the two hops the tests above skip: bytes -> file -> executor.submit.

    The real call crosses a spawn ProcessPoolExecutor, so capture what gets
    submitted rather than what the worker eventually does.
    """
    created = _patch_executors(monkeypatch)

    wav = tmp_path / "clip.wav"
    sf.write(wav, np.zeros(2400, dtype=np.float32), 24000)

    assert media.convert_audio_bytes_to_text(wav.read_bytes(), "small", "en") == "London"

    fn, args = created[0].submitted[0]
    assert fn is media._whisper_transcribe_in_current_process
    assert args[1:] == ("small", "en", False)


def test_file_entrypoint_forwards_temperature_fallback_to_worker(monkeypatch):
    created = _patch_executors(monkeypatch)

    assert media.convert_audio_file_to_text("/tmp/clip.wav", temperature_fallback=True) == "London"

    fn, args = created[0].submitted[0]
    assert fn is media._whisper_transcribe_in_current_process
    assert args == ("/tmp/clip.wav", "small", None, True)


def test_parent_reuses_one_spawned_worker_across_calls(monkeypatch):
    """Two calls share one spawned worker.

    Pins the parent-side contract: the pool is constructed once, with
    ``spawn`` (CUDA is not fork-safe) and ``max_workers=1`` (one resident
    model). Reuse of the worker's *loaded model* is pinned by the worker-side
    cache test below, which is where the startup cost actually lives.
    """
    created = _patch_executors(monkeypatch)

    media.convert_audio_file_to_text("/tmp/a.wav")
    media.convert_audio_file_to_text("/tmp/b.wav")

    assert len(created) == 1
    assert len(created[0].submitted) == 2
    assert created[0].init_kwargs["max_workers"] == 1
    assert created[0].init_kwargs["initializer"] is media._init_whisper_worker
    assert created[0].init_kwargs["initargs"] == (FAKE_WHISPER_DEVICE,)
    mp_context = created[0].init_kwargs["mp_context"]
    assert isinstance(mp_context, BaseContext)
    assert mp_context.get_start_method() == "spawn"


@pytest.mark.parametrize(
    "fake_init_and_transcribe",
    [
        _assert_whisper_worker_uses_parent_device_without_omni,
        _assert_hf_whisper_loader_uses_parent_device_without_omni,
    ],
)
def test_spawned_whisper_worker_uses_parent_device_without_omni(monkeypatch, fake_init_and_transcribe):
    """Ensure that _whisper_transcribe_in_current_process doesn't import omni."""
    # Unset backend autoload since we use a fake device name to avoid confusion
    monkeypatch.setattr(media, "_select_whisper_device", lambda: FAKE_WHISPER_DEVICE)
    monkeypatch.delenv("TORCH_DEVICE_BACKEND_AUTOLOAD", raising=False)

    # Run the patched wrapper around transcribe in proc that validates omni isn't needed
    transcriber = media._get_transcriber()
    transcriber.submit(fake_init_and_transcribe).result(timeout=60)


def test_release_forces_a_new_process_pool(monkeypatch):
    created = _patch_executors(monkeypatch)

    media.convert_audio_file_to_text("/tmp/a.wav")
    media.release_audio_transcriber()
    media.convert_audio_file_to_text("/tmp/b.wav")

    assert len(created) == 2
    assert created[0].shutdown_calls == 1


def test_worker_loads_each_model_size_once(monkeypatch):
    """The worker loads each model once on the device selected by the parent."""
    loaded_sizes: list[str] = []
    loaded_devices: list[str] = []

    class FakeModel:
        def transcribe(self, path, **kwargs):
            return {"text": "London"}

    def load_model(size, device):
        loaded_sizes.append(size)
        loaded_devices.append(device)
        return FakeModel()

    monkeypatch.setitem(sys.modules, "whisper", SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(media, "_serialize_whisper_model_download", lambda model_size: nullcontext())
    monkeypatch.setattr(media, "_activate_whisper_device", lambda device: None)
    media._init_whisper_worker(FAKE_WHISPER_DEVICE)

    media._whisper_transcribe_in_current_process("/tmp/a.wav", "small")
    media._whisper_transcribe_in_current_process("/tmp/b.wav", "small")

    assert loaded_sizes == ["small"]
    assert loaded_devices == [FAKE_WHISPER_DEVICE]

    # The ASR escalation path asks the same worker for a stronger model.
    media._whisper_transcribe_in_current_process("/tmp/c.wav", "large-v3")

    assert loaded_sizes == ["small", "large-v3"]
    assert loaded_devices == [FAKE_WHISPER_DEVICE, FAKE_WHISPER_DEVICE]


@pytest.mark.parametrize(
    ("second_outcome", "recovers"),
    [
        ([("London", "cpu")], True),
        ([BrokenProcessPool("second")], False),
    ],
)
def test_broken_pool_is_discarded_and_retried_once(monkeypatch, second_outcome, recovers):
    """A dead worker is discarded and the call retried exactly once.

    The retry either succeeds, or -- if the replacement also dies -- fails with
    both pools discarded and no executor left installed.
    """
    created = _patch_executors(
        monkeypatch,
        outcomes_per_executor=([BrokenProcessPool("first")], second_outcome),
    )

    if recovers:
        assert media.convert_audio_file_to_text("/tmp/a.wav") == "London"
    else:
        with pytest.raises(BrokenProcessPool):
            media.convert_audio_file_to_text("/tmp/a.wav")
        assert created[1].shutdown_calls == 1
        assert media._TRANSCRIBER is None

    assert len(created) == 2  # discarded the first, retried on a fresh one
    assert created[0].shutdown_calls == 1


@pytest.mark.parametrize(
    "error",
    [RuntimeError("CUDA out of memory"), KeyboardInterrupt()],
    ids=["Exception", "BaseException"],
)
def test_transcription_failure_propagates_and_discards_the_worker(monkeypatch, error):
    """Any failure -- an Exception or a BaseException like KeyboardInterrupt --
    propagates AND tears the worker down.

    It arrives as the task's own exception, not ``BrokenProcessPool``, but the
    worker -- and its resident model -- is still discarded, restoring the old
    one-process-per-call isolation. It is not retried; the next call builds a
    fresh worker.
    """
    created = _patch_executors(monkeypatch, outcomes_per_executor=([error],))

    with pytest.raises(type(error)):
        media.convert_audio_file_to_text("/tmp/a.wav")

    assert len(created) == 1  # not retried
    assert created[0].shutdown_calls == 1
    assert media._TRANSCRIBER is None

    assert media.convert_audio_file_to_text("/tmp/b.wav") == "London"
    assert len(created) == 2  # a fresh worker for the next call


def test_whisper_resident_vram_is_zero_until_a_gpu_result(monkeypatch):
    """CPU fallback and in-flight loads must not hide engine leaks on the last GPU."""
    assert media.whisper_resident_vram_gib() == 0.0
    assert media.whisper_resident_device_index() is None

    created = _patch_executors(monkeypatch, outcomes_per_executor=([("London", "cpu")],))
    media.convert_audio_file_to_text("/tmp/a.wav", "small")

    assert created[0].submitted
    assert media.whisper_resident_vram_gib() == 0.0
    assert media.whisper_resident_device_index() is None


def test_whisper_resident_vram_tracks_gpu_device_after_success(monkeypatch):
    _patch_executors(
        monkeypatch,
        outcomes_per_executor=([("London", "cuda:1", 2.5), ("Paris", "cuda:1", 9.6)],),
    )
    media.convert_audio_file_to_text("/tmp/a.wav", "small")
    assert media.whisper_resident_device_index() == 1
    assert media.whisper_resident_vram_gib() == pytest.approx(2.5)

    media.convert_audio_file_to_text("/tmp/b.wav", "large-v3")
    assert media.whisper_resident_device_index() == 1
    assert media.whisper_resident_vram_gib() == pytest.approx(9.6)

    media.release_audio_transcriber()
    assert media.whisper_resident_vram_gib() == 0.0
    assert media.whisper_resident_device_index() is None


def test_whisper_unmeasured_gpu_result_credits_zero(monkeypatch):
    """A GPU device without a reserved reading must not invent a size-table credit."""
    _patch_executors(monkeypatch, outcomes_per_executor=([("London", "cuda:0")],))
    media.convert_audio_file_to_text("/tmp/a.wav", "not-a-whisper-size")
    assert media.whisper_resident_device_index() == 0
    assert media.whisper_resident_vram_gib() == 0.0


def test_whisper_resident_vram_uses_child_reserved(monkeypatch):
    _patch_executors(monkeypatch, outcomes_per_executor=([("London", "cuda:0", 1.0)],))
    media.convert_audio_file_to_text("/tmp/a.wav", "small")
    assert media.whisper_resident_vram_gib() == pytest.approx(1.0)


def test_whisper_resident_vram_does_not_cap_measured_reserved(monkeypatch):
    _patch_executors(monkeypatch, outcomes_per_executor=([("London", "cuda:0", 20.0)],))
    media.convert_audio_file_to_text("/tmp/a.wav", "small")
    assert media.whisper_resident_vram_gib() == pytest.approx(20.0)


def test_whisper_unknown_size_uses_measured_reserved(monkeypatch):
    _patch_executors(monkeypatch, outcomes_per_executor=([("London", "cuda:0", 3.0)],))
    media.convert_audio_file_to_text("/tmp/a.wav", "not-a-whisper-size")
    assert media.whisper_resident_vram_gib() == pytest.approx(3.0)


def test_disabled_backend_autoload_is_explained(monkeypatch):
    """Ensure disabling backend autoload & passing a device that's OOT/not a torch attr raises"""
    monkeypatch.setattr(media, "torch", SimpleNamespace())
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

    with pytest.raises(RuntimeError, match="TORCH_DEVICE_BACKEND_AUTOLOAD"):
        media._activate_whisper_device("unregistered:0")


def test_cleanup_whisper_allowance_is_zero_on_cpu(monkeypatch):
    from tests.helpers import clean

    monkeypatch.setattr(media, "whisper_resident_vram_gib", lambda: 11.0)
    monkeypatch.setattr(media, "whisper_resident_device_index", lambda: None)
    assert clean._whisper_vram_allowance() == (0.0, None)


def test_cleanup_whisper_allowance_maps_logical_gpu(monkeypatch):
    from tests.helpers import clean

    monkeypatch.setattr(media, "whisper_resident_vram_gib", lambda: 2.5)
    monkeypatch.setattr(media, "whisper_resident_device_index", lambda: 1)
    monkeypatch.setattr(clean, "get_physical_device_indices", lambda devices: [7] if devices == [1] else [])
    assert clean._whisper_vram_allowance() == (2.5, 7)


def test_whisper_has_no_size_table():
    assert not hasattr(media, "_WHISPER_VRAM_GIB")
    assert not hasattr(media, "_WHISPER_VRAM_GIB_DEFAULT")
