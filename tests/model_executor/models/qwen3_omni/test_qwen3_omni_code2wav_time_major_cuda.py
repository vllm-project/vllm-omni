# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.qwen3_omni.test_qwen3_omni_code2wav_time_major import (
    make_code2wav,
    reference_waveform,
)

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)]


def _cuda_code2wav(monkeypatch, dtype: torch.dtype):
    model = make_code2wav(monkeypatch, {"codec_fused_snake": True, "codec_time_major_conv": True})
    model = model.to(device="cuda", dtype=dtype)
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    assert model._time_major_stack is not None
    return model


@pytest.mark.parametrize(("dtype", "tol"), [(torch.float32, 1e-4), (torch.bfloat16, 3e-2)])
@pytest.mark.parametrize(("rows", "frames"), [(1, 1), (3, 29), (2, 50)])
@torch.inference_mode()
def test_time_major_stack_matches_reference_on_cuda(monkeypatch, dtype, tol, rows, frames):
    model = _cuda_code2wav(monkeypatch, dtype)
    hidden = torch.randn(rows, frames, model.config.hidden_size, device="cuda", dtype=dtype)

    expected = reference_waveform(model, hidden).float()
    actual = model._decode_waveform(hidden).float()

    assert actual.shape == expected.shape == (rows, 1, 1920 * frames - 555)
    scale = expected.abs().max().clamp_min(1e-6)
    torch.testing.assert_close(actual / scale, expected / scale, rtol=0, atol=tol)


@torch.inference_mode()
def test_time_major_stack_replays_in_cuda_graph(monkeypatch):
    model = _cuda_code2wav(monkeypatch, torch.bfloat16)
    hidden = torch.randn(2, 50, model.config.hidden_size, device="cuda", dtype=torch.bfloat16)
    eager = model._decode_waveform(hidden)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = model._decode_waveform(hidden)
    graph.replay()
    torch.accelerator.synchronize()

    torch.testing.assert_close(captured, eager, rtol=0, atol=0)


def test_time_major_stack_falls_back_without_triton_on_cuda(monkeypatch):
    import vllm.triton_utils as triton_utils

    model = _cuda_code2wav(monkeypatch, torch.bfloat16)
    monkeypatch.setattr(triton_utils, "HAS_TRITON", False)
    model.enable_time_major_conv()
    assert model._time_major_stack is None
