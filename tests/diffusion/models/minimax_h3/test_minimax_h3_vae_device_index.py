# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for OmniPlatform.supports_device_module_context in MiniMaxH3VideoVAE."""

from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3.vae import (
    MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    MiniMaxH3VideoVAE,
)
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _FakeParam:
    """Minimal parameter stand-in reporting an arbitrary torch.device."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.device = device
        self.dtype = dtype


class _FakeModel:
    def __init__(self) -> None:
        self.parallel_tiling = False
        self.clip_length = None

    def encode_images(self, image, use_fp16_latent=True):
        assert use_fp16_latent is True
        return [torch.zeros(1, 4, 1, 2, 2, dtype=torch.float32)]

    def encode_videos(self, frames, use_fp16_latent=True):
        assert use_fp16_latent is True
        return [torch.zeros(1, 4, 2, 2, 2, dtype=torch.float32)]


class _FakeDeviceModule:
    """Typed device module stand-in supporting ``device`` and ``manual_seed``."""

    def __init__(
        self,
        *,
        device: Callable[[torch.device], AbstractContextManager[None]],
        manual_seed: Callable[[int], None],
    ) -> None:
        self.device = device
        self.manual_seed = manual_seed


class _MissingDeviceAttrModule:
    """Device module omitting the ``.device`` attribute."""

    def __init__(self, *, manual_seed: Callable[[int], None]) -> None:
        self.manual_seed = manual_seed


class _RaisingDevicePropertyModule:
    """Device module whose ``.device`` attribute raises on getattr."""

    def __init__(self, *, manual_seed: Callable[[int], None]) -> None:
        self.manual_seed = manual_seed

    @property
    def device(self):
        raise AssertionError("device_module.device must not be accessed when capability is False")


def _set_device_module_context(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    monkeypatch.setattr(vae_module.current_omni_platform, "supports_device_module_context", lambda: supported)


def _make_vae(device: torch.device, device_module: object) -> MiniMaxH3VideoVAE:
    vae = object.__new__(MiniMaxH3VideoVAE)
    vae.model = _FakeModel()
    vae.device_module = device_module
    vae.parallel_size = 1
    vae.decode_only = False
    vae.config_dict = {
        "latent_channels": 4,
        "latents_mean": [0.0] * 4,
        "latents_std": [1.0] * 4,
    }
    param = _FakeParam(device)
    vae.parameters = lambda: iter([param])  # type: ignore[method-assign]
    return vae


def _install_recording_accelerator(monkeypatch: pytest.MonkeyPatch, events: list[tuple]) -> None:
    @contextmanager
    def fake_device_index(index):
        events.append(("enter", index))
        try:
            yield
        finally:
            events.append(("exit", index))

    monkeypatch.setattr(torch.accelerator, "device_index", fake_device_index)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())


def test_platform_supports_device_module_context_by_default():
    assert OmniPlatform.supports_device_module_context() is True


@pytest.mark.parametrize("method", ["encode_image", "encode_video"])
@pytest.mark.parametrize(
    "device",
    [torch.device("cuda", 1), torch.device("privateuseone", 2)],
)
def test_keyframe_reseeding_uses_device_module_context_when_flag_true(monkeypatch, method, device):
    _set_device_module_context(monkeypatch, True)
    events: list[tuple] = []

    def _forbid_accelerator(*args, **kwargs):
        raise AssertionError("torch.accelerator.device_index must not be called when capability is True")

    @contextmanager
    def _record_device_ctx(target):
        events.append(("device_enter", target))
        try:
            yield
        finally:
            events.append(("device_exit", target))

    monkeypatch.setattr(torch.accelerator, "device_index", _forbid_accelerator)
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: nullcontext())
    monkeypatch.setattr(vae_module, "_minimax_h3_keyframe_encode_context", lambda _dev: nullcontext())

    device_module = _FakeDeviceModule(
        device=_record_device_ctx,
        manual_seed=lambda seed: events.append(("manual_seed", seed)),
    )
    vae = _make_vae(device, device_module)

    if method == "encode_image":
        out = vae.encode_image(Image.new("RGB", (16, 16)))
        assert out.dtype == torch.float32
    else:
        frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
        rows, shape = vae.encode_video(frames)
        assert rows.dtype == torch.float32
        assert shape == (2, 2, 2)

    assert events == [
        ("device_enter", device),
        ("manual_seed", MINIMAX_H3_KEYFRAME_ENCODE_SEED),
        ("device_exit", device),
    ]


@pytest.mark.parametrize("method", ["encode_image", "encode_video"])
@pytest.mark.parametrize(
    ("device", "expected_index"),
    [
        (torch.device("privateuseone", 2), 2),
        (torch.device("privateuseone"), None),
        (torch.device("cuda", 1), 1),
    ],
)
@pytest.mark.parametrize("device_attr_kind", ["raises_on_call", "raises_on_getattr", "missing"])
def test_keyframe_reseeding_uses_accelerator_device_index_when_flag_false(
    monkeypatch, method, device, expected_index, device_attr_kind
):
    _set_device_module_context(monkeypatch, False)
    events: list[tuple] = []
    _install_recording_accelerator(monkeypatch, events)
    monkeypatch.setattr(vae_module, "_minimax_h3_keyframe_encode_context", lambda _dev: nullcontext())

    def _forbid_device(*args, **kwargs):
        raise RuntimeError("device_module.device() is unsupported on this platform")

    def _record_seed(seed: int) -> None:
        events.append(("manual_seed", seed))

    device_module: object
    if device_attr_kind == "raises_on_call":
        device_module = _FakeDeviceModule(device=_forbid_device, manual_seed=_record_seed)
    elif device_attr_kind == "raises_on_getattr":
        device_module = _RaisingDevicePropertyModule(manual_seed=_record_seed)
    else:
        device_module = _MissingDeviceAttrModule(manual_seed=_record_seed)

    vae = _make_vae(device, device_module)
    if method == "encode_image":
        out = vae.encode_image(Image.new("RGB", (16, 16)))
        assert out.dtype == torch.float32
    else:
        frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
        rows, shape = vae.encode_video(frames)
        assert rows.dtype == torch.float32
        assert shape == (2, 2, 2)

    assert events == [
        ("enter", expected_index),
        ("manual_seed", MINIMAX_H3_KEYFRAME_ENCODE_SEED),
        ("exit", expected_index),
    ]


@pytest.mark.parametrize("device", [torch.device("cpu"), torch.device("cpu", 0)])
def test_keyframe_device_context_returns_nullcontext_on_cpu_when_flag_false(monkeypatch, device):
    _set_device_module_context(monkeypatch, False)

    def _fail(*args, **kwargs):
        raise AssertionError("torch.accelerator.device_index must not be called for CPU")

    monkeypatch.setattr(torch.accelerator, "device_index", _fail)
    vae = _make_vae(device, _RaisingDevicePropertyModule(manual_seed=_fail))
    ctx = vae._keyframe_device_context(device)
    assert isinstance(ctx, nullcontext)
    with ctx:
        pass


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("method", ["encode_image", "encode_video"])
def test_keyframe_reseeding_on_cpu_skips_accelerator_and_device_module(monkeypatch, supported, method):
    _set_device_module_context(monkeypatch, supported)

    def _fail(*args, **kwargs):
        raise AssertionError("CPU keyframe encode must not call device_index or device_module")

    monkeypatch.setattr(torch.accelerator, "device_index", _fail)
    device_module = _FakeDeviceModule(device=_fail, manual_seed=_fail)
    vae = _make_vae(torch.device("cpu"), device_module)

    if method == "encode_image":
        out = vae.encode_image(Image.new("RGB", (16, 16)))
        assert out.dtype == torch.float32
    else:
        frames = np.zeros((2, 16, 16, 3), dtype=np.uint8)
        rows, shape = vae.encode_video(frames)
        assert rows.dtype == torch.float32
        assert shape == (2, 2, 2)
