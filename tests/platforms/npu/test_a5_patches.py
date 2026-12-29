# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for A5 (Ascend 950 PR) patch wiring.

The A5 logic lives in the shared NPU platform files (``npu/__init__.py`` for
device detection, ``npu/models/qwen3_tts.py`` for the Qwen3-TTS
patch). The tests load those modules from source with fake Qwen3-TTS
dependencies, so they validate the patch contract without loading real model
or NPU kernels. A5 device detection is exercised with a fake
``vllm_ascend.device.device_config`` module.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _repo_root() -> Path:
    marker = Path("vllm_omni") / "platforms" / "npu" / "models"
    for parent in Path(__file__).resolve().parents:
        if (parent / marker).is_dir():
            return parent
    raise FileNotFoundError(f"could not locate repo root containing {marker}")


def _load_source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _load_npu_init(monkeypatch: pytest.MonkeyPatch):
    _install_fake_module(monkeypatch, "vllm")
    _install_fake_module(
        monkeypatch,
        "vllm.logger",
        init_logger=lambda _name: SimpleNamespace(debug=lambda *_: None),
    )
    path = _repo_root() / "vllm_omni" / "platforms" / "npu" / "__init__.py"
    return _load_source_module("vllm_omni_test_npu_init", path)


def _load_qwen3_tts_code2wav_patch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    a5: bool,
):
    class FakePromptEmbedsBuilder:
        pass

    class FakeCode2Wav:
        def __init__(self, *, vllm_config, prefix=""):
            pass

        def load_weights(self, weights):
            pass

    fake_prompt_builder = _install_fake_module(
        monkeypatch,
        "vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder",
        Qwen3TTSPromptEmbedsBuilder=FakePromptEmbedsBuilder,
        mel_spectrogram=lambda *_args, **_kwargs: torch.empty(0),
    )
    fake_talker = _install_fake_module(
        monkeypatch,
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker",
        Qwen3TTSPromptEmbedsBuilder=FakePromptEmbedsBuilder,
    )
    _install_fake_module(
        monkeypatch,
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav",
        Qwen3TTSCode2Wav=FakeCode2Wav,
    )
    _install_fake_module(monkeypatch, "vllm_omni")
    _install_fake_module(monkeypatch, "vllm_omni.model_executor")
    _install_fake_module(monkeypatch, "vllm_omni.model_executor.models")
    pkg_qwen3_tts = _install_fake_module(
        monkeypatch,
        "vllm_omni.model_executor.models.qwen3_tts",
        prompt_embeds_builder=fake_prompt_builder,
        qwen3_tts_talker=fake_talker,
    )
    # Mark the package fakes as real packages so the patch's lazy submodule
    # imports (e.g. ``qwen3_tts_code2wav``) resolve inside the harness.
    pkg_qwen3_tts.__path__ = []
    _install_fake_module(
        monkeypatch,
        "vllm_omni.platforms",
        current_omni_platform=SimpleNamespace(is_npu=lambda: False),
    )
    _install_fake_module(monkeypatch, "vllm_omni.platforms.npu", is_a5=lambda: a5)
    _install_fake_module(monkeypatch, "vllm")
    _install_fake_module(monkeypatch, "vllm.config", VllmConfig=object)
    _install_fake_module(
        monkeypatch,
        "vllm.logger",
        init_logger=lambda _name: SimpleNamespace(info=lambda *_: None, debug=lambda *_: None),
    )
    _install_fake_module(monkeypatch, "vllm_ascend")
    _install_fake_module(monkeypatch, "vllm_ascend.utils", maybe_trans_nz=lambda weight: weight)
    _install_fake_module(monkeypatch, "torch_npu", npu_format_cast=lambda weight, _fmt: weight)

    path = _repo_root() / "vllm_omni" / "platforms" / "npu" / "models" / "qwen3_tts.py"
    module = _load_source_module("vllm_omni_test_qwen3_tts_code2wav_patch", path)
    return module, fake_prompt_builder, fake_talker


def test_is_a5_detects_a5_device(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_npu_init(monkeypatch)
    _install_fake_module(monkeypatch, "vllm_ascend")
    _install_fake_module(monkeypatch, "vllm_ascend.device")
    _install_fake_module(monkeypatch, "vllm_ascend.device.device_config", is_950=lambda: True)

    assert module.is_a5() is True

    class NpuDevice:
        type = "npu"

    assert module.is_a5(NpuDevice()) is True
    assert module.is_a5(torch.device("cpu")) is False


def test_is_a5_falls_back_false_without_is_950(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_npu_init(monkeypatch)
    # Older vllm-ascend releases have no `is_950`; detection must fall back.
    _install_fake_module(monkeypatch, "vllm_ascend")
    _install_fake_module(monkeypatch, "vllm_ascend.device")
    _install_fake_module(monkeypatch, "vllm_ascend.device.device_config")

    assert module.is_a5(torch.device("cuda")) is False
    assert module.is_a5() is False


def test_qwen3_tts_patch_swaps_prompt_builder_on_a5(monkeypatch: pytest.MonkeyPatch) -> None:
    module, fake_prompt_builder, fake_talker = _load_qwen3_tts_code2wav_patch(
        monkeypatch,
        a5=True,
    )
    original = fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder

    module.apply_qwen3_tts_patches()

    assert fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder is not original
    assert fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder is fake_talker.Qwen3TTSPromptEmbedsBuilder

    module.apply_qwen3_tts_patches()
    assert fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder is fake_talker.Qwen3TTSPromptEmbedsBuilder


def test_qwen3_tts_patch_keeps_prompt_builder_off_a5(monkeypatch: pytest.MonkeyPatch) -> None:
    module, fake_prompt_builder, fake_talker = _load_qwen3_tts_code2wav_patch(
        monkeypatch,
        a5=False,
    )
    original = fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder

    module.apply_qwen3_tts_patches()

    assert fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder is original
    assert fake_talker.Qwen3TTSPromptEmbedsBuilder is original


def test_a5_prompt_patch_sets_cpu_mel_front_end_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    module, fake_prompt_builder, fake_talker = _load_qwen3_tts_code2wav_patch(
        monkeypatch,
        a5=True,
    )
    original = fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder

    module.apply_qwen3_tts_patches()

    # The A5 builder keeps the base implementation and only opts into the CPU
    # mel front-end, because the NPU has no torch.stft.
    builder_cls = fake_prompt_builder.Qwen3TTSPromptEmbedsBuilder
    assert builder_cls is not original
    assert builder_cls._mel_spectrogram_on_cpu is True
    assert fake_talker.Qwen3TTSPromptEmbedsBuilder is builder_cls


def test_qwen3_tts_code2wav_patch_skips_fractal_z_conv_cast_on_a5(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, _, _ = _load_qwen3_tts_code2wav_patch(monkeypatch, a5=True)
    linear_weights = []
    conv_weights = []

    def prepare_linear(weight):
        linear_weights.append(weight)
        return weight

    def format_conv(weight, fmt):
        conv_weights.append((weight, fmt))
        return weight

    monkeypatch.setattr(module, "maybe_trans_nz", prepare_linear)
    monkeypatch.setattr(module.torch_npu, "npu_format_cast", format_conv)

    class FakeDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)
            self.conv = torch.nn.Conv1d(4, 4, 3)
            self.deconv = torch.nn.ConvTranspose1d(4, 4, 4)
            self.grouped_conv = torch.nn.Conv1d(4, 4, 3, groups=2)
            self.cache_precompute_calls = 0
            self._npu_incremental = None

        def precompute_snake_caches(self):
            self.cache_precompute_calls += 1

    class FakeCode2Wav:
        def __init__(self, *, vllm_config, prefix=""):
            self.vllm_config = vllm_config
            self.prefix = prefix
            self.decoder = FakeDecoder()

        def _npu_decoder_runtime_dtype(self, _device):
            return torch.float16

        def load_weights(self, weights):
            assert list(weights) == []
            return {"loaded"}

    target = _install_fake_module(
        monkeypatch,
        "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav",
        Qwen3TTSCode2Wav=FakeCode2Wav,
    )
    module.apply_qwen3_tts_code2wav_patch()

    model = target.Qwen3TTSCode2Wav(
        vllm_config=SimpleNamespace(
            device_config=SimpleNamespace(device=torch.device("cpu")),
            model_config=SimpleNamespace(),
            additional_config={"npu_incremental_codec": False},
        ),
        prefix="stage1",
    )
    assert model.load_weights(iter(())) == {"loaded"}

    assert model.prefix == "stage1"
    assert model.decoder.linear.weight.dtype is torch.float16
    assert [weight.data_ptr() for weight in linear_weights] == [model.decoder.linear.weight.data_ptr()]
    # On A5 convs keep the contiguous ND layout: no FRACTAL_Z cast is issued.
    assert conv_weights == []
    assert model.decoder.cache_precompute_calls == 1


@pytest.mark.parametrize(
    "additional,connector,eager,enabled",
    [
        ({}, {}, False, True),
        ({"npu_incremental_codec": False}, {}, False, False),
        ({"npu_incremental_codec": False}, {"npu_incremental_codec": True}, False, True),
        ({"npu_incremental_codec": True}, {"npu_incremental_codec": False}, False, False),
        ({}, {}, True, False),
        ({"npu_incremental_codec": True}, {}, True, False),
        ({}, {"npu_incremental_codec": True}, True, False),
    ],
    ids=[
        "default",
        "stage-opt-out",
        "connector-opt-in",
        "connector-opt-out",
        "eager-default",
        "eager-stage",
        "eager-connector",
    ],
)
def test_qwen3_tts_incremental_loader_gates(monkeypatch, additional, connector, eager, enabled):
    module, _, _ = _load_qwen3_tts_code2wav_patch(monkeypatch, a5=False)
    incremental = Mock()
    _install_fake_module(
        monkeypatch,
        "vllm_omni.platforms.npu.layers.incremental_codec",
        NPUIncrementalCodec=incremental,
    )
    decoder = torch.nn.Linear(2, 2)
    previous = Mock()
    decoder._npu_incremental = previous
    model = SimpleNamespace(
        decoder=decoder,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(stage_connector_config={"extra": connector}, enforce_eager=eager),
            additional_config=additional,
            device_config=SimpleNamespace(device="cpu"),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
        ),
    )

    def load_weights(self, weights):
        previous.close.assert_called_once_with()
        assert self.decoder._npu_incremental is None
        return {"loaded"}

    monkeypatch.setattr(module, "_original_load_weights", load_weights)
    monkeypatch.setattr(module, "_prepare_npu_decoder_weights", lambda _: None)
    assert module._patched_load_weights(model, []) == {"loaded"}
    if enabled:
        incremental.assert_called_once_with(decoder, slots=4, max_batch=1, chunk_frames=25)
        assert decoder._npu_incremental is incremental.return_value
    else:
        incremental.assert_not_called()
        assert decoder._npu_incremental is None
