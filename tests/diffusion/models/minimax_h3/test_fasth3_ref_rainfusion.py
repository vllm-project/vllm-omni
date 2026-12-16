# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.minimax_h3.fasth3_checkpoint import FastH3CheckpointSpec, FastH3OmniCheckpointSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def config():
    rf = SimpleNamespace(parallel={}, image_sparsity=0.9, sparse_type="rf_v3", precision="mix")
    spec = SimpleNamespace(backend="RAINFUSION_ATTN", block_sparse=rf)
    return SimpleNamespace(
        diffusion_attention_config=SimpleNamespace(resolve_with_source=lambda *_: (spec, None)),
        parallel_config=SimpleNamespace(ulysses_degree=2, ring_degree=1, allgather_degree=1),
    )


def test_omni_ref_opt_in(monkeypatch):
    cfg = config()
    omni = FastH3OmniCheckpointSpec()
    monkeypatch.delenv("FASTH3_OMNI_RAINFUSION", raising=False)
    with pytest.raises(ValueError, match="FASTVIDEO_VSA"):
        omni.check_serving_contract(partition="ref2va", od_config=cfg)
    monkeypatch.setenv("FASTH3_OMNI_RAINFUSION", "1")
    omni.check_serving_contract(partition="ref2va", od_config=cfg)
    with pytest.raises(ValueError, match="FASTVIDEO_VSA"):
        FastH3CheckpointSpec().check_serving_contract(partition="fl2va", od_config=cfg)
    with pytest.raises(ValueError, match="task-type"):
        omni.check_serving_contract(partition="fl2va", od_config=cfg)


@pytest.mark.parametrize("bad", ["no_image", "wire", "ring", "cp", "dtype", "local"])
def test_reject_ineligible_ref(monkeypatch, bad):
    monkeypatch.setenv("FASTH3_OMNI_RAINFUSION", "1")
    cfg = config()
    rf = cfg.diffusion_attention_config.resolve_with_source()[0].block_sparse
    if bad == "no_image":
        rf.image_sparsity = 0
    elif bad == "wire":
        rf.parallel["quantized_comm"] = True
    elif bad == "ring":
        cfg.parallel_config.ring_degree = 2
    elif bad == "cp":
        cfg.parallel_config.allgather_degree = 2
    elif bad == "dtype":
        rf.precision = "bf16"
    else:
        cfg.parallel_config.ulysses_degree = 1
    with pytest.raises(ValueError, match="FastH3 Ref requires"):
        FastH3OmniCheckpointSpec().check_serving_contract(partition="ref2va", od_config=cfg)


def test_gloo_conditioning_preserves_tensors(monkeypatch):
    import torch

    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline

    cpu_group = object()
    device_group = object()
    group = SimpleNamespace(cpu_group=cpu_group, device_group=device_group, ranks=[0, 1], rank_in_group=0, world_size=2)
    stub = SimpleNamespace(text_encoder_group=group, device=torch.device("cpu"))
    cls = pipeline.MiniMaxH3Pipeline
    stub._encoder_group_broadcast_tensor = cls._encoder_group_broadcast_tensor.__get__(stub)
    queue = []

    def broadcast(tensor, src, group):
        assert src == 0 and group is cpu_group and tensor.device.type == "cpu"
        if stub.text_encoder_group.rank_in_group == 0:
            queue.append(tensor.clone())
        else:
            tensor.copy_(queue.pop(0))

    monkeypatch.setattr(pipeline, "_host_conditioning", lambda _: True)
    monkeypatch.setattr(pipeline.dist, "broadcast", broadcast)
    ids = torch.tensor([[7, 8, 9]], dtype=torch.long)
    visual = {"pixel_values": torch.randn(12, 4).bfloat16(), "image_grid_thw": torch.tensor([[1, 3, 4]])}
    cls._distribute_encode_inputs(stub, ids, dict(visual))
    group.rank_in_group = 1
    received = {}
    assert torch.equal(cls._distribute_encode_inputs(stub, None, received), ids)
    assert not queue and received.keys() == visual.keys()
    for key in visual:
        torch.testing.assert_close(received[key], visual[key], rtol=0, atol=0)
