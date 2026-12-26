# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _check_rank(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method="file://" + rendezvous)
    try:
        pipe = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
        nn.Module.__init__(pipe)
        model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
        nn.Module.__init__(model)
        pipe.transformer = model
        model.token_refiner = nn.Sequential(nn.Identity())
        model.condition_proj = nn.Linear(3, 5)
        pipe._native_text_modules = tuple(
            (ref(layer), layer.forward.__func__)
            for subtree in (model.condition_proj, model.token_refiner)
            for layer in subtree.modules()
        )
        pipe._reuse_refined_text = True
        pipe.eval()
        group = SimpleNamespace(cpu_group=dist.group.WORLD)
        with patch("vllm.distributed.get_tp_group", return_value=group), torch.no_grad():
            assert pipe._can_reuse_npu_text()
            if rank == 1:
                hook = model.register_forward_pre_hook(lambda *args: None)
            assert not pipe._can_reuse_npu_text()
            if rank == 1:
                hook.remove()
            if rank == 0:
                model.train()
            assert not pipe._can_reuse_npu_text()
            model.eval()
            with torch.set_grad_enabled(rank == 0):
                assert not pipe._can_reuse_npu_text()
            if rank == 1:
                model.condition_proj._diffusion_lora_active_slices = (True,)
            assert not pipe._can_reuse_npu_text()
            if rank == 1:
                del model.condition_proj._diffusion_lora_active_slices
            assert pipe._can_reuse_npu_text()
            pipe._reuse_refined_text = rank == 0
            assert not pipe._can_reuse_npu_text()
            pipe._reuse_refined_text = True
            if rank == 1:
                original = MiniMaxH3DiTModel.forward
                MiniMaxH3DiTModel.forward = lambda *args, **kwargs: None
            try:
                assert not pipe._can_reuse_npu_text()
            finally:
                if rank == 1:
                    MiniMaxH3DiTModel.forward = original
            if rank == 0:
                model.token_refiner[0] = nn.Identity()
            assert not pipe._can_reuse_npu_text()
            if rank == 1:
                pipe.transformer = nn.Identity()
            assert not pipe._can_reuse_npu_text()
    finally:
        dist.destroy_process_group()


def test_refiner_policy_agrees_across_tp_ranks(tmp_path):
    mp.spawn(_check_rank, args=(str(tmp_path / "rendezvous"),), nprocs=2)


def test_npu_text_residency_preserves_replaced_encoder_api(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as image
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
    nn.Module.__init__(encoder)
    monkeypatch.setattr(MiniMaxH3Qwen3VLEncoder, "encode_ids", lambda self, ids: ids[:, None])
    monkeypatch.setattr(encoder, "load_to_device", lambda: None)
    ids = torch.tensor([3, 5, 0])
    tags = torch.tensor([1, 1])
    monkeypatch.setattr(image, "minimax_h3_image_presentation", lambda *args, **kwargs: (ids, tags, 2))
    monkeypatch.setattr(image, "_broadcast_tensor", lambda hidden, **kwargs: hidden)
    pipe = SimpleNamespace(
        _dit_rank=0,
        text_encoder_tp_size=4,
        od_config=SimpleNamespace(enforce_eager=True),
        tokenizer=None,
        text_encoder=encoder,
        device=SimpleNamespace(type="npu"),
        _uses_manual_component_offload=lambda module: False,
    )
    hidden, actual_tags = MiniMaxH3ImagePipeline._encode_text(pipe, "input", [], prepared=(ids, tags, 2, {}))
    assert torch.equal(hidden, ids[:2, None])
    assert actual_tags is tags


def test_encode_ids_respects_replaced_encode_signature():
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    def encode(ids, *, pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw):
        return ids[:, None]

    device = SimpleNamespace(type="npu")
    encoder = SimpleNamespace(
        device_target=device,
        is_loaded=True,
        parameters=lambda: iter([SimpleNamespace(device=device)]),
        cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
        _encode=encode,
    )
    ids = torch.tensor([3, 5])
    result = MiniMaxH3Qwen3VLEncoder.encode_ids(encoder, ids, return_on_device=True)
    assert torch.equal(result, ids[:, None])
