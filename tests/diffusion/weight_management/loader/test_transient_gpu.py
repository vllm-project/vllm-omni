# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native CUDA calibration of execution-device storage peaks and real FP8 writer events."""

import gc
import json
import logging
from pathlib import Path

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from tests.diffusion.weight_management.loader import test_hsdp_loader_gpu as hsdp
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.weight_management.loader.transient import WriteTransientPeak
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=2)]
_HSDP_WORKER = hsdp.worker


def test_cuda_peak_counts_distinct_transient_storage_capacity():
    """Large unrelated/permanent/host allocations cannot contaminate the actual CUDA tensor peak."""
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 1:
        pytest.skip("requires allocated CUDA")
    device = current_omni_platform.get_torch_device(0)
    current_omni_platform.set_device(device)
    permanent = torch.empty(1024 * 1024, device=device)
    unrelated = torch.empty(1024 * 1024, device=device)
    host = torch.empty(1024 * 1024, device="cpu")
    peak = WriteTransientPeak(device, (permanent,))
    with peak.scope("dit", (host, permanent)):
        value = torch.empty(13, dtype=torch.float32, device=device)
        view = value[:1]
        weak = StorageWeakRef(value.untyped_storage())
        pulse = torch.empty(11, dtype=torch.float32, device=device)
        permanent.zero_()
        assert peak.peaks == {"dit": 96}
        del pulse, value
        gc.collect()
        assert not weak.expired()
        del view
        gc.collect()
        assert weak.expired()
        torch.empty(4, dtype=torch.float32, device=device)
        torch.empty(4096, device="meta")
        assert peak.peaks == {"dit": 96}
    assert unrelated.numel() == host.numel() == 1024 * 1024


class _Events(logging.Handler):
    """Capture public scalar event fields without retaining any device tensors."""

    def __init__(self):
        """Initialize a fresh event collection for one actual Omni worker."""
        super().__init__()
        self.events = []

    def emit(self, record):
        """Accept both the interim module logger and the final standard event prefix."""
        message = record.getMessage()
        if "write_transient_peak " in message:
            fields = message.split("write_transient_peak ", 1)[1]
            self.events.append(dict(field.split("=", 1) for field in fields.split()))


def _observed_worker(rank, root, strategy, quantized):
    """Run every unchanged native HSDP gate, then validate the production write event."""
    logger = logging.getLogger("vllm_omni.diffusion.weight_management.loader.writer")
    handler = _Events()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        _HSDP_WORKER(rank, root, strategy, quantized)
        (event,) = handler.events
        assert event["component"] == "dit"
        assert int(event["quant_layer_bytes"]) == 2048
        assert int(event["peak_bytes"]) > int(event["quant_layer_bytes"])
        (Path(root) / f"transient-rank-{rank}.json").write_text(json.dumps(event, sort_keys=True))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


def test_two_rank_native_fp8_writer_emits_one_actual_peak(tmp_path, monkeypatch):
    """Genuine Omni/NCCL/FP8, local shards, forwards and CuMem sleep/wake remain required."""
    monkeypatch.setattr(hsdp, "worker", _observed_worker)
    hsdp.test_two_rank_native_hsdp_values_forward_and_sleep(tmp_path, "full", True)
    for rank in range(2):
        event = json.loads((tmp_path / f"transient-rank-{rank}.json").read_text())
        assert event["component"] == "dit" and int(event["peak_bytes"]) > 2048
