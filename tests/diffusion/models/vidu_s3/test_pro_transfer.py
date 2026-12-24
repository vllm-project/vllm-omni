# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Vidu S3 TP4 memory policy, without a production checkpoint."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.vidu_s3 import pro_transfer as offload

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_retention_selects_whole_packed_expert_buffers():
    prefix = "vidu_blocks.0.x_mlp.experts.linear_fc1."
    tensors = {
        "attention.weight": torch.zeros(64),
        prefix + "weight": torch.zeros(32, dtype=torch.uint8),
        prefix + "channel_scale": torch.ones(4),
        prefix + "group_scale": torch.ones(4, dtype=torch.uint8),
    }
    assert not offload.select_experts(tensors.items(), 31)
    assert list(offload.select_experts(tensors.items(), 35)) == [prefix + "weight"]
    expected = [prefix + "weight", prefix + "group_scale"]
    assert list(offload.select_experts(tensors.items(), 36)) == expected
    tensors[prefix + "weight"] = torch.zeros(64, dtype=torch.uint8)[:32]
    with pytest.raises(ValueError, match="independently allocated"):
        offload.select_experts(tensors.items(), 32)


@pytest.fixture
def cpu_uploader(monkeypatch):
    events = []

    class Event:
        def __init__(self, device):
            self.pending = False

        def synchronize(self):
            assert self.pending
            events.append("wait")
            self.pending = False

        def record(self):
            assert not self.pending
            self.pending = True
            events.append("record")

    monkeypatch.setattr(offload, "_CHUNK_BYTES", 12)
    monkeypatch.setattr(offload, "MIN_STAGED_BYTES", 4)
    monkeypatch.setattr(torch, "Event", Event)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    return offload._Upload(torch.device("cpu")), events


def test_uploader_waits_before_reusing_pinned_slot(cpu_uploader):
    copy, events = cpu_uploader
    data = torch.arange(11, dtype=torch.float32)
    assert torch.equal(copy(data), data)
    assert events == ["record", "record", "wait", "record", "wait", "record"]


def test_retain_uploaded_expert_rank_slice(tmp_path, cpu_uploader):
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.vidu_s3.pro_offload import OfflineStageCache
    from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

    def model():
        root = layer = torch.nn.Module()
        for key in "block.x_mlp.experts.linear_fc1".split("."):
            child = torch.nn.Module()
            layer.add_module(key, child)
            layer = child
        layer.tp_partition = "column"
        layer.register_buffer("weight", torch.empty(4, 8, dtype=torch.uint8))
        return root

    name = "block.x_mlp.experts.linear_fc1.weight"
    data = torch.arange(128, dtype=torch.uint8).view(4, 4, 8)
    path = tmp_path / "expert.safetensors"
    save_file({name: data}, path)
    cache = OfflineStageCache()
    first = model()
    load_weights(first, path, tp_rank=2, tp_size=4, resident_buffers=cache.experts)
    # Use the staged copy path on CPU, preserving the load -> upload -> retain order.
    transfer, _ = cpu_uploader
    first._apply(transfer)
    cache.retain_experts(first)
    saved = cache.experts[name]
    assert saved.untyped_storage().nbytes() == data[2].nbytes
    assert torch.equal(saved, data[2])
    second = model()
    load_weights(second, path, tp_rank=2, tp_size=4, resident_buffers=cache.experts)
    assert second.get_buffer(name).data_ptr() == saved.data_ptr()
