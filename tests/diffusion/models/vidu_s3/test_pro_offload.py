# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Vidu S3 TP4 memory policy, without a production checkpoint."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.vidu_s3 import pro_offload as offload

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


def test_realtime_reserve_uses_largest_outstanding_upload():
    backbone = nn.Linear(8, 8, bias=False)
    backbone.register_buffer("resident", torch.empty(2048, device="meta"))
    refiner = nn.Linear(8, 9)
    encoder = nn.Linear(10, 12, bias=False)
    assert offload.pending_upload_bytes(backbone, refiner, encoder) == 10 * 12 * 4
    assert offload.pending_upload_bytes(backbone, refiner) == (8 * 9 + 9) * 4


def test_master_restored_on_stage_change_and_abort(monkeypatch):
    monkeypatch.setattr(offload, "_MIN_STAGED_BYTES", 8)
    monkeypatch.setattr(offload, "upload", lambda module, device: module.to("meta"))

    def stage():
        module = nn.Module()
        layer = module.proj = nn.Module()
        layer.register_buffer("weight", torch.arange(16))
        return offload.StreamingStage(module, backbone=False)

    backbone, refiner = stage(), stage()
    master = backbone.module.proj.weight
    monkeypatch.setattr(offload.dist, "all_reduce", lambda value, group: None)
    weights = offload.StreamingWeights(nn.Identity(), torch.device("cpu"), backbone, refiner, object())
    with weights.use(backbone):
        assert backbone.module.proj.weight.is_meta
    with weights.encode():
        assert backbone.module.proj.weight is master
        assert not backbone.masters
    with weights.use(backbone):
        pass
    with pytest.raises(RuntimeError, match="abort"):
        with weights.use(refiner):
            assert backbone.module.proj.weight is master
            assert refiner.module.proj.weight.is_meta
            raise RuntimeError("abort")
    weights.close_session()
    assert weights.active is None and not refiner.masters
    assert torch.equal(refiner.module.proj.weight, torch.arange(16))


def test_uploader_waits_before_reusing_pinned_slot(monkeypatch):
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
    monkeypatch.setattr(offload, "_MIN_STAGED_BYTES", 4)
    monkeypatch.setattr(torch, "Event", Event)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    copy = offload._Upload(torch.device("cpu"))
    data = torch.arange(11, dtype=torch.float32)
    assert torch.equal(copy(data), data)
    assert events == ["record", "record", "wait", "record", "wait", "record"]


def test_checkpoint_change_invalidates_reuse(tmp_path):
    import json

    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": {"weight": "part.safetensors"}}))
    (tmp_path / "config.json").write_text("{}")
    shard = tmp_path / "part.safetensors"
    shard.write_bytes(b"before")
    cache = offload.OfflineStageCache()
    device = torch.device("cpu")
    cache.bind(path, 2, device)
    cache.experts["weight"] = torch.ones(1)
    cache.bind(path, 2, device)
    assert cache.experts
    shard.write_bytes(b"new data")
    cache.bind(path, 2, device)
    assert not cache.experts
    cache.experts["weight"] = torch.ones(1)
    cache.bind(path, 3, device)
    assert not cache.experts


def test_reuse_rank_slice_preserves_checkpoint_validation(tmp_path):
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.vidu_s3.weights import load_weights

    class Shard(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Module()
            self.layer.tp_partition = "column"
            self.layer.register_buffer("weight", torch.empty(4, dtype=torch.uint8))

    path = tmp_path / "expert.safetensors"
    data = torch.arange(16, dtype=torch.uint8).view(4, 4)
    save_file({"layer.weight": data}, str(path))
    model = Shard()
    load_weights(model, path, tp_rank=2, tp_size=4)
    assert torch.equal(model.layer.weight, data[2])
    old = {"layer.weight": model.layer.weight}
    warm = Shard()
    load_weights(warm, path, tp_rank=2, tp_size=4, resident_buffers=old)
    assert warm.layer.weight.data_ptr() == model.layer.weight.data_ptr()
    invalid = {"layer.weight": data[2].float()}
    with pytest.raises(ValueError, match="cached weight"):
        load_weights(Shard(), path, tp_rank=2, tp_size=4, resident_buffers=invalid)
    with pytest.raises(ValueError, match="expected stored shape"):
        load_weights(Shard(), path, tp_rank=2, tp_size=3, resident_buffers=old)


def test_cached_tables_depend_on_cpu_embeddings():
    calls = []

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.x_adamod = nn.Identity()

        def precompute_adaln(self, times):
            calls.append(1)
            self.register_buffer("x_modulation", times[0] + 1, persistent=False)
            self.x_adamod = None

    cache = offload.OfflineStageCache()
    time = torch.tensor([1.0])
    cold, warm, changed = Block(), Block(), Block()
    cache.precompute([cold], (time,))
    cache.precompute([warm], (time.clone(),))
    assert len(calls) == 1 and warm.x_adamod is None
    assert torch.equal(cold.x_modulation, warm.x_modulation)
    assert not warm.state_dict()
    time.add_(1)
    cache.precompute([changed], (time,))
    assert len(calls) == 2 and changed.x_modulation.item() == 3


@pytest.mark.parametrize("fail", [False, True])
def test_overlap_upload_joins_the_copy_thread(monkeypatch, fail):
    from contextlib import nullcontext
    from threading import Event

    copying = Event()
    finish = Event()
    events: list[str | tuple[object, object]] = []

    class Stream:
        device_index = 0

        def wait_stream(self, other):
            events.append((self, other))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    def upload(module, device):
        copying.set()
        assert finish.wait(5)
        if fail:
            raise RuntimeError("copy failed")
        events.append("copied")

    main, copy = Stream(), Stream()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: main)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda index: nullcontext())
    monkeypatch.setattr(torch, "Stream", lambda device: copy)
    monkeypatch.setattr(offload.dist, "all_reduce", lambda value, group: None)
    monkeypatch.setattr(offload, "upload", upload)
    with pytest.raises(RuntimeError, match="copy failed") if fail else nullcontext():
        with offload.overlap_upload(nn.Identity(), torch.device("cpu"), object()):
            assert copying.wait(5)
            events.append("prepared")
            finish.set()
    assert events == [(copy, main), "prepared"] + ([] if fail else ["copied", (main, copy)])
