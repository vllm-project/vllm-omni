# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 validates model topology independently of unified weight placement."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch import nn

from tests.diffusion.models.magi2.test_native_packing import _tiny_model
from tests.diffusion.models.magi2.test_pipeline_magi2 import _topology_config
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.models.magi2 import unified_build
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import (
    Magi2Pipeline,
    _Magi2UnifiedComponent,
    _validate_native_topology,
)
from vllm_omni.diffusion.models.magi2.turbo_vae import Magi2TurboVAEDecoder
from vllm_omni.diffusion.weight_management.components import ShardGroupSpec
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.policy import parse_unified_config
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def unified_worker():
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_backend(owner=owner)


def _validate(components=None, **parallel):
    config = _topology_config(
        weight_backend="unified",
        model_class_name="Magi2Pipeline",
        diffusion_offload_policy={"components": components} if components else None,
        additional_config={},
        **parallel,
    )
    parse_unified_config(config)
    _validate_native_topology(config)


@pytest.mark.parametrize("components", [None, {"transformer": {"mode": "module"}}, {"dit": {"mode": "layer"}}])
def test_single_worker_accepts_unified_placement(components):
    _validate(components)


@pytest.mark.parametrize("transfer", ["rank-local", "allgather"])
def test_sequence_parallel_workers_do_not_require_data_parallelism(transfer):
    policy = {"dit": {"mode": "layer", "weight_transfer": transfer}}
    _validate(policy, sequence_parallel_size=4, ulysses_degree=4)


def test_allgather_with_data_and_sequence_parallelism():
    policy = {"dit": {"mode": "layer", "weight_transfer": "allgather"}}
    _validate(policy, data_parallel_size=2, sequence_parallel_size=2, ulysses_degree=2)


@pytest.mark.parametrize(
    ("parallel", "message"),
    [
        ({"text_encoder_tp_size": 2, "tensor_parallel_size": 2}, "text_encoder_tp_size"),
        ({"data_parallel_size": 2, "tensor_parallel_size": 2}, "tensor_parallel_size"),
        ({"data_parallel_size": 2, "cfg_parallel_size": 2}, "CFG"),
        ({"data_parallel_size": 4, "vae_patch_parallel_size": 4}, "vae_patch_parallel_size"),
    ],
)
def test_unified_preserves_model_parallel_constraints(parallel, message):
    with pytest.raises(ValueError, match=message):
        _validate(**parallel)


@pytest.mark.parametrize(
    ("group", "shard"),
    [
        (Magi2ParallelGroup(None, 1, 0), None),
        (Magi2ParallelGroup(None, 2, 1, replicated_sequence=True), None),
        (Magi2ParallelGroup(None, 2, 1), ShardGroupSpec("magi2_moe_heads", 2, 1)),
    ],
    ids=["single", "tp", "sp"],
)
def test_only_sp_head_shards_need_an_extra_sharing_coordinate(monkeypatch, group, shard):
    monkeypatch.setattr(unified_build, "get_magi2_ep_group", lambda: group)
    model = nn.Module()
    model.transformer = _tiny_model()
    model.video_decoder = nn.Module()
    model.video_decoder.module = nn.Linear(2, 2)
    model.image_vae = nn.Identity()
    model.audio_decoder = nn.Identity()
    model.text_encoder = nn.Identity()
    unified_build.declare_native_components(model)
    catalog = build_catalog(model)
    catalog.require_complete()
    assert catalog.entries["transformer"].decl.shard_group == shard
    assert catalog.entries["video_decoder"].roots == ("video_decoder.module",)


def _preview_decode_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        pipeline = Magi2Pipeline.__new__(Magi2Pipeline)
        nn.Module.__init__(pipeline)
        pipeline._parallel_group = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
        pipeline._distributed_video_decode = True
        pipeline._is_output_rank = rank == 0
        pipeline._unified_weights = True
        pipeline.device_str = "cpu"
        pipeline.dtype = torch.float32
        decoder = Magi2TurboVAEDecoder.__new__(Magi2TurboVAEDecoder)
        nn.Module.__init__(decoder)
        pipeline.video_decoder = _Magi2UnifiedComponent(decoder)
        latent = torch.zeros(1, 3, 1, 2, 2)
        coordinator = SimpleNamespace(world_size=2, rank_in_group=rank, cpu_group=dist.group.WORLD)
        with pytest.MonkeyPatch.context() as patch, torch.inference_mode():
            patch.setattr(parallel_state, "get_world_group", lambda: coordinator)
            execute = Mock(return_value=latent)
            decoder.distributed_executor = SimpleNamespace(execute=execute)
            patch.setattr(decoder, "is_distributed_enabled", lambda: True)
            load = Mock(side_effect=torch.OutOfMemoryError("load decoder") if rank == 1 else None, return_value=None)
            hook = decoder.register_forward_pre_hook(load)
            with pytest.raises(RuntimeError, match="load decoder"), pipeline._output_rank_work():
                pipeline._decode_video(latent)
            load.assert_called_once()
            execute.assert_not_called()
            hook.remove()
            with pipeline._output_rank_work():
                video = pipeline._decode_video(latent)
            execute.assert_called_once()
            assert (video is not None) == (rank == 0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_preview_distributed_decode_stops_before_tiles_on_peer_load_failure(tmp_path):
    torch.multiprocessing.spawn(_preview_decode_worker, args=(tmp_path / "rendezvous",), nprocs=2)
