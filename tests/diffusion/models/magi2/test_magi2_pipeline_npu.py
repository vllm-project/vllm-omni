# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU parity tests for MAGI-2 pipeline pinned D2H transfer and input overlap."""

from __future__ import annotations

from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2 import pipeline as base
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A2"}, num_cards=1),
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def _npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU")
    torch.manual_seed(42)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("frames", "tail"), [(1, 1), (16, 0), (17, 1), (33, 1)])
@torch.inference_mode()
def test_pinned_video_to_host_matches_synchronous_transfer_on_npu(monkeypatch, dtype, frames, tail):
    video = torch.linspace(-1.2, 1.2, 3 * frames * 64 * 48, device="npu", dtype=dtype).reshape(3, frames, 64, 48)

    pin_flags: list[bool] = []
    pinned_results: list[bool] = []
    real_empty = torch.empty

    def spy_empty(*args, **kwargs):
        tensor = real_empty(*args, **kwargs)
        if kwargs.get("device") == "cpu":
            pin_flags.append(bool(kwargs.get("pin_memory", False)))
            pinned_results.append(tensor.is_pinned())
        return tensor

    monkeypatch.setattr(torch, "empty", spy_empty)

    expected = base._video_to_host(video, pin_memory=False, tail=tail)
    actual = base._video_to_host(video, pin_memory=True, tail=tail)

    assert pin_flags == [False, True]
    assert pinned_results == [False, True]
    assert actual.shape == (frames + tail, 64, 48, 3)
    assert actual.dtype == np.uint8
    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, expected)
    if tail:
        np.testing.assert_array_equal(actual[-1], actual[-2])


@torch.inference_mode()
def test_overlap_inputs_enabled_and_bit_exact_on_npu(monkeypatch):
    group = Magi2ParallelGroup(None, 1, 0)
    assert base._resolve_overlap_inputs(
        group,
        deterministic=False,
        hsdp_dp=False,
        step_execution=False,
        streaming_output=False,
        reference_degree=1,
        encoder_degree=1,
        text_encoder_tp=1,
    )
    assert not base._resolve_overlap_inputs(
        group,
        deterministic=True,
        hsdp_dp=False,
        step_execution=False,
        streaming_output=False,
        reference_degree=1,
        encoder_degree=1,
        text_encoder_tp=1,
    )

    pipe = base.Magi2VideoPipeline.__new__(base.Magi2VideoPipeline)
    nn.Module.__init__(pipe)
    pipe.device_str = "npu:0"
    monkeypatch.setattr(pipe, "_component_on_device", nullcontext)
    pipe.image_vae = SimpleNamespace(encode_video=lambda x, use_sample: x)
    pipe.audio_vae = SimpleNamespace(encode=lambda x: x)
    started = Event()

    def encode_text(_prompt, _groups):
        if pipe._overlap_inputs:
            assert started.wait(5)
        return torch.ones((4, 8), device="npu:0", dtype=torch.bfloat16)

    pipe.text_encoder = SimpleNamespace(encode=encode_text)
    media = base._RequestMedia(images=["first.png", "ref.png"], first_frame=0)
    groups = [{"image": "ref.png"}]
    monkeypatch.setattr(base, "build_reference_groups", lambda *a, **kw: groups)

    def load_first(_name, w, h):
        started.set()
        return np.full((h, w, 3), 120, dtype=np.uint8)

    monkeypatch.setattr(base, "prepare_first_frame", load_first)
    monkeypatch.setattr(base, "prepare_reference_image", lambda _name: np.full((1, 4, 4, 3), 64, dtype=np.uint8))

    pipe._overlap_inputs = False
    serial = pipe._encode_conditions("prompt", media, 4, 4)

    pipe._overlap_inputs = True
    started.clear()
    overlapped = pipe._encode_conditions("prompt", media, 4, 4)

    for key in ("text", "first_frame", "ref_images"):
        torch.testing.assert_close(overlapped[key], serial[key], rtol=0, atol=0)
