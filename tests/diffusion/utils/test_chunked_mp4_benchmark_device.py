# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_omni.diffusion.utils.chunked_video import PinnedChunkRing

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("device_name", ["cuda:1", "mps"])
def test_benchmark_synchronizes_selected_nondefault_device(monkeypatch, tmp_path, device_name):
    path = Path(__file__).resolve().parents[3] / "benchmarks/diffusion/chunked_mp4.py"
    spec = importlib.util.spec_from_file_location("chunked_mp4_device_benchmark", path)
    assert spec is not None and spec.loader is not None
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    target = torch.device(device_name)
    current = torch.device("cuda:0") if target.type == "cuda" else target
    assert torch.get_device_module(target) is torch.get_device_module(current)
    source = tmp_path / "input.pt"
    output = tmp_path / "consumer.json"
    torch.save(torch.ones((1, 3, 2, 16, 24)) * 0.25, source)
    synchronization, transfers = [], []
    original_to = torch.Tensor.to

    def move(tensor, *args, **kwargs):
        if args and args[0] == target:
            transfers.append(args[0])
            return tensor
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", move)

    def module_synchronize(device=None):
        synchronization.append(current if device is None else device)

    def mps_synchronize():
        synchronization.append(current)

    module = SimpleNamespace(synchronize=mps_synchronize if target.type == "mps" else module_synchronize)
    monkeypatch.setattr(torch, "get_device_module", lambda device: module)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device: synchronization.append(device))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(path),
            "--input",
            str(source),
            "--device",
            str(target),
            "--iterations",
            "1",
            "--warmup",
            "0",
            "--chunk-frames",
            "1",
            "--transfer-slots",
            "0",
            "--output",
            str(output),
        ],
    )
    benchmark.main()
    assert transfers == [target, target]
    assert synchronization == [target, target]
    result = json.loads(output.read_text())
    assert result["device"] == str(target)
    assert len(result["samples"]) == 1
    assert result["samples"][0]["bytes"][0] > 0
    assert (tmp_path / result["samples"][0]["files"][0]).is_file()


def test_transfer_ready_event_uses_source_device_stream(monkeypatch):
    source = Mock()
    source.device = torch.device("cuda:1")
    host = Mock()
    producer_stream = Mock()
    copy_stream = MagicMock()
    ready, landed = Mock(), Mock()
    events = iter((ready, landed))
    current_stream = Mock(return_value=producer_stream)
    monkeypatch.setattr(torch, "Event", lambda: next(events))
    monkeypatch.setattr(torch.accelerator, "current_stream", current_stream)
    ring = object.__new__(PinnedChunkRing)
    ring._stream = copy_stream
    assert ring._issue_copy(host, source) is landed
    current_stream.assert_called_once_with(source.device)
    ready.record.assert_called_once_with(producer_stream)
    copy_stream.wait_event.assert_called_once_with(ready)
    host.copy_.assert_called_once_with(source, non_blocking=True)
    landed.record.assert_called_once_with(copy_stream)
