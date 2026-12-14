# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.ops import talker_frame_state as rows

pytestmark = pytest.mark.core_model


def _inputs(n, dtype, device):
    hidden = torch.empty((n, 8), dtype=dtype, device=device)
    stops = torch.zeros((3, n), dtype=torch.bool, device=device)
    stops[1, ::2] = True
    stops[2] = True
    return hidden, stops


def _expected(hidden, flags):
    return hidden.new_full((len(flags), 2), float("-inf")).scatter_(1, flags[:, None].long(), 0.0)


@pytest.mark.cpu
@pytest.mark.skipif(not HAS_TRITON, reason="Triton is unavailable")
def test_stop_rows_interpreter():
    subprocess.run(
        [sys.executable, "-m", "tests.model_executor.models.minicpmo_4_5.test_talker_frame_state"],
        cwd=Path(__file__).resolve().parents[4],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
        timeout=180,
    )


@pytest.mark.cpu
def test_gate_and_launch_failure(monkeypatch):
    hidden, stops = _inputs(3, torch.float32, "cpu")
    key = (hidden.device, hidden.dtype)
    assert not rows.stop_rows_supported(hidden, stops, 1)
    monkeypatch.setattr(rows, "_STATE", {key: True})
    assert not rows.stop_rows_supported(hidden, stops.T, 1)
    assert not rows.stop_rows_supported(hidden, stops, -1)
    assert not rows.stop_rows_supported(hidden, stops, 3)
    assert not rows.stop_rows_supported(hidden[:2], stops, 1)

    def fail(*args):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(rows, "_launch", fail)
    assert torch.equal(rows.build_stop_rows(hidden, stops, 1), _expected(hidden, stops[1]))
    assert rows._STATE[key] is False


@hardware_test(res={"cuda": ["L4", "H100", "H200"]}, num_cards=1)
@pytest.mark.skipif(
    not HAS_TRITON or not torch.cuda.is_available() or torch.version.hip is not None, reason="CUDA only"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stop_rows_graph_and_warmup_failure(dtype, monkeypatch):
    monkeypatch.setattr(rows, "_STATE", {})
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        MiniCPMO45OmniTTSForConditionalGeneration as Talker,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import TalkerCudaKStepState

    device = torch.device("cuda", torch.accelerator.current_device_index())
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert not rows.warmup_stop_rows(device, dtype)
    model = SimpleNamespace(_codec_eos_id=3, _codec_fused_prelude=False, _hidden_size=128)
    Talker.warmup_kstep_sampling_kernels(model, device, dtype=dtype, frames=25, max_rows=1)
    assert rows._STATE[device, dtype]
    for n in (1, 13, 64):
        hidden, masks = _inputs(n, dtype, device)
        state = (
            model._cuda_kstep_workspaces[1, 25, device, dtype]
            if n == 1
            else TalkerCudaKStepState.allocate(n, 25, device)
        )
        stops = state.stops
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = rows.build_stop_rows(hidden, stops, 1)
        assert rows.stop_rows_supported(hidden, stops, 1)
        for flags in masks:
            stops[1].copy_(flags)
            graph.replay()
            assert torch.equal(out, _expected(hidden, flags))
    rows._STATE.clear()
    monkeypatch.setattr(rows, "_launch", lambda *args: 1 / 0)
    assert not rows.warmup_stop_rows(device, dtype)
    assert rows._STATE[hidden.device, dtype] is False


if __name__ == "__main__":
    for dtype in (torch.float32, torch.bfloat16):
        for n in (1, 13, 64):
            hidden, stops = _inputs(n, dtype, "cpu")
            for frame in range(3):
                assert torch.equal(
                    rows._launch(hidden.new_empty((n, 2)), stops, frame), _expected(hidden, stops[frame])
                )
