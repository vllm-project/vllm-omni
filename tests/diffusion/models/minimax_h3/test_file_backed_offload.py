# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise file-backed staging with asynchronous device transfers."""

import gc
import hashlib
import weakref
from concurrent.futures import wait
from itertools import count
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.file_backed_offload import FileBackedBlockOffloader
from vllm_omni.diffusion.offloader.block_cache import BlockCache
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


_DEFAULT_SHAPES = ((8, 8),) * 4


def _make_offloader(tmp_path, device, shapes=_DEFAULT_SHAPES):
    # More blocks than slots force reuse; distinct weights expose overwrites.
    model = nn.Module()
    model.blocks = nn.ModuleList()
    header = b"{}"
    data = bytearray(len(header).to_bytes(8, "little") + header)
    blocks = []
    for index, shape in enumerate(shapes):
        model.blocks.append(nn.Linear(shape[1], shape[0], bias=False, device="meta", dtype=torch.bfloat16))
        value = torch.full(shape, index + 1, dtype=torch.bfloat16)
        raw = value.view(torch.uint8).numpy().tobytes()
        offset = len(data)
        data.extend(raw)
        source = {
            "shard": "weights.bin",
            "file_offset": offset,
            "bytes": len(raw),
            "concat_offset": 0,
            "source_name": f"blocks.{index}.weight",
        }
        entry = {
            "runtime_name": f"blocks.{index}.weight",
            "shape": shape,
            "dtype": "BF16",
            "bytes": len(raw),
            "buffer_offset": 0,
            "sources": [source],
        }
        blocks.append({"parameters": [entry], "bytes": len(raw)})
    (tmp_path / "weights.bin").write_bytes(data)
    manifest = {
        "model_path": str(tmp_path),
        "shards": [
            {
                "shard": "weights.bin",
                "header_bytes": 10,
                "file_bytes": len(data),
                "header_sha256": hashlib.sha256(header).hexdigest(),
            }
        ],
        "blocks": blocks,
        "resident_tensors": [],
    }
    return FileBackedBlockOffloader(model, model.blocks, manifest, device), model


@pytest.fixture
def cpu_offloader(tmp_path, monkeypatch, request):
    offloader, model = _make_offloader(tmp_path, torch.device("cpu"), getattr(request, "param", _DEFAULT_SHAPES))
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw))
    monkeypatch.setattr(torch, "Stream", MagicMock())
    monkeypatch.setattr(torch, "Event", MagicMock())
    monkeypatch.setattr(torch.accelerator, "current_stream", MagicMock())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda device: None)
    offloader.activate()
    try:
        yield offloader
    finally:
        offloader.deactivate()
    assert offloader.cache is None
    assert all(layer.weight.is_meta for layer in model.blocks)


@pytest.mark.cpu
def test_tiered_cache_reuses_only_ready_weights(cpu_offloader, monkeypatch):
    offloader = cpu_offloader
    n = offloader.max_bytes
    allocated = count(0, n)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device: next(allocated))
    budgets = iter([(n, 0), (n, 2 * n), (n, 4 * n), (0, 4 * n), (0, 0)])
    monkeypatch.setattr(BlockCache, "budget", lambda self, ram, gpu: next(budgets))
    for step, (reads, uploads) in enumerate([(4, 4), (3, 4), (1, 2), (0, 0), (4, 4)]):
        offloader.begin_step(step, 5 - step)
        before = offloader.stats.copy()
        with offloader.run():
            for index in range(4):
                with offloader.layer(index) as layer:
                    assert (layer.weight == index + 1).all()
        assert offloader.stats["blocks_read"] - before["blocks_read"] == reads
        assert offloader.stats["h2d_bytes"] - before["h2d_bytes"] == uploads * n


@pytest.mark.cpu
def test_cache_promotion_and_eviction_with_zero_allocation_delta(cpu_offloader, monkeypatch):
    offloader = cpu_offloader
    n = offloader.max_bytes
    budgets = iter([(2 * n, 0), (2 * n, 1 << 20), (0, 1 << 20), (0, 0)])
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(BlockCache, "budget", lambda self, ram, gpu: next(budgets))
    outputs = []
    for step in range(4):
        offloader.begin_step(step, 4 - step)
        with offloader.run():
            for index in range(4):
                with offloader.layer(index) as layer:
                    outputs.append(layer.weight.clone())
    assert offloader.stats["blocks_read"] == 4 + 2 + 0 + 4
    assert offloader.stats["h2d_bytes"] == (4 + 4 + 0 + 4) * n
    for i, weights in enumerate(outputs):
        assert (weights.cpu() == i % 4 + 1).all()


@pytest.mark.cpu
@pytest.mark.parametrize("cpu_offloader", [((2, 2), (1, 2))], indirect=True)
def test_tiered_cache_promotes_later_block_to_refill_ram(cpu_offloader, monkeypatch):
    offloader = cpu_offloader
    budgets = iter([(4, 0), (8, 4), (8, 4)])
    monkeypatch.setattr(BlockCache, "budget", lambda self, ram, gpu: next(budgets))
    allocated = count(0, 4)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device: next(allocated))
    for step, (ram, gpu, reads, uploads) in enumerate([({1}, set(), 2, 12), ({0}, {1}, 1, 12), ({0}, {1}, 0, 8)]):
        offloader.begin_step(step, 3 - step)
        before = offloader.stats.copy()
        with offloader.run():
            for index in range(2):
                with offloader.layer(index) as layer:
                    assert (layer.weight == index + 1).all()
        assert offloader.cache.ram.keys() == ram
        assert offloader.cache.ready == gpu
        assert offloader.stats["blocks_read"] - before["blocks_read"] == reads
        assert offloader.stats["h2d_bytes"] - before["h2d_bytes"] == uploads


@pytest.mark.cpu
@pytest.mark.parametrize("cpu_offloader", [((1, 2), (2, 2), (2, 2), (2, 2))], indirect=True)
def test_tiered_cache_early_promotion_does_not_release_a_reused_slot(cpu_offloader, monkeypatch):
    offloader = cpu_offloader
    budgets = iter([(4, 0), (8, 4)])
    allocated = iter([0, 4])
    monkeypatch.setattr(BlockCache, "budget", lambda self, ram, gpu: next(budgets))
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device: next(allocated))
    for step in range(2):
        offloader.begin_step(step, 3 - step)
        with offloader.run():
            for index in range(4):
                with offloader.layer(index) as layer:
                    assert (layer.weight == index + 1).all()
                if step == 1 and index == 0:
                    wait(offloader.futures.values())


@pytest.mark.cpu
def test_unused_failed_prefetch_cannot_publish_a_partial_ram_block(cpu_offloader, tmp_path, monkeypatch):
    offloader = cpu_offloader
    monkeypatch.setattr(BlockCache, "budget", lambda self, ram, gpu: (4 * offloader.max_bytes, 0))
    offloader.begin_step(0, 2)
    (tmp_path / "weights.bin").write_bytes(b"")
    with pytest.raises(EOFError), offloader.run():
        wait(offloader.futures.values())
    assert offloader.cache is None
    assert not offloader.futures and not offloader.handles


@pytest.mark.cpu
def test_step_failure_releases_cache_with_live_traceback(cpu_offloader, monkeypatch):
    offloader = cpu_offloader
    n = offloader.max_bytes
    monkeypatch.setattr(BlockCache, "budget", lambda self, ram, gpu: (0, 2 * n))
    usage = iter([0, n, n])
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda device: next(usage))
    buffers: list[weakref.ReferenceType[torch.Tensor]] = []
    empty = torch.empty

    def allocate(*args, **kwargs):
        if buffers:
            raise torch.OutOfMemoryError("device allocation failed")
        tensor = empty(*args, **kwargs)
        buffers.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(torch.OutOfMemoryError) as error:
        offloader.begin_step(1, 2)
    offloader.deactivate()
    assert error.value.__traceback__ is not None
    assert buffers[0]() is None


@pytest.fixture
def device():
    if current_omni_platform.get_device_count() == 0:
        pytest.skip("Accelerator required for file-backed staging")
    return current_omni_platform.get_torch_device(0)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_cuda_cache_promotion_and_eviction(tmp_path, device, monkeypatch):
    offloader, _ = _make_offloader(tmp_path, device)
    n = offloader.max_bytes
    budgets = iter([(2 * n, 0), (2 * n, 1 << 20), (0, 1 << 20), (0, 0)])
    monkeypatch.setattr(BlockCache, "budget", lambda self, ram, gpu: next(budgets))
    outputs = []
    offloader.activate()
    try:
        for step in range(4):
            offloader.begin_step(step, 4 - step)
            with offloader.run():
                for index in range(4):
                    with offloader.layer(index) as layer:
                        outputs.append(layer.weight.clone())
    finally:
        offloader.deactivate()
    assert offloader.stats["blocks_read"] == 4 + 2 + 0 + 4
    assert offloader.stats["h2d_bytes"] == (4 + 4 + 0 + 4) * n
    for i, weights in enumerate(outputs):
        assert (weights.cpu() == i % 4 + 1).all()


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_reused_slots_preserve_in_flight_weights(tmp_path, device, monkeypatch):
    offloader, model = _make_offloader(tmp_path, device)
    outputs = []
    inflight_h2d = []
    inflight_compute = []
    submit = offloader._submit

    def observe_and_submit(index, slot):
        if index >= offloader.num_slots:
            inflight_h2d.append(not offloader.h2d_done[slot].query())
            inflight_compute.append(not offloader.compute_done[slot].query())
        submit(index, slot)

    monkeypatch.setattr(offloader, "_submit", observe_and_submit)
    offloader.activate()
    try:
        # Keep both streams busy, then verify that reuse was actually submitted
        # while the previous transfer and computation were still in flight.
        delay = torch.ones((2048, 2048), device=device, dtype=torch.bfloat16)
        copy_scratch = torch.empty_like(delay)
        compute_scratch = torch.empty_like(delay)
        torch.accelerator.synchronize(device)
        # MI300 clears 32 matmuls before the host reaches the first reuse.
        with offloader.copy_stream:
            for _ in range(256):
                torch.mm(delay, delay, out=copy_scratch)
        for _ in range(2):
            with offloader.run():
                for index in range(4):
                    with offloader.layer(index):
                        for _ in range(32):
                            torch.mm(delay, delay, out=compute_scratch)
                        outputs.append(model.blocks[index].weight.clone())
        torch.accelerator.synchronize(device)
        assert any(inflight_h2d), "no staging slot was reused while its H2D transfer was in flight"
        assert any(inflight_compute), "no staging slot was reused while its computation was in flight"
        for index, output in enumerate(outputs):
            assert torch.equal(output.cpu(), torch.full((8, 8), index % 4 + 1, dtype=torch.bfloat16))
    finally:
        offloader.deactivate()
    assert not offloader.cpu_slots and not offloader.gpu_slots


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_reuses_copy_stream_across_activations(tmp_path, device):
    offloader, model = _make_offloader(tmp_path, device)
    inputs = torch.ones((1, 8), device=device, dtype=torch.bfloat16)
    stream_ids = []

    for _ in range(2):
        try:
            with offloader.run():
                assert offloader.copy_stream is not None
                stream_ids.append(offloader.copy_stream.stream_id)
                for index, block in enumerate(model.blocks):
                    with offloader.layer(index):
                        output = block(inputs)
                    expected = torch.full((1, 8), 8 * (index + 1), dtype=torch.bfloat16)
                    assert torch.equal(output.cpu(), expected)
        finally:
            offloader.deactivate()
        assert offloader.copy_stream is None
        assert not offloader.cpu_slots and not offloader.gpu_slots
        assert all(block.weight.is_meta for block in model.blocks)

    assert stream_ids[0] == stream_ids[1]


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
def test_read_failure_releases_staging_even_with_traceback(tmp_path, device):
    offloader, model = _make_offloader(tmp_path, device)
    original_weights = [layer.weight for layer in model.blocks]
    offloader.activate()
    cpu_storage = [weakref.ref(slot.untyped_storage()) for slot in offloader.cpu_slots]
    gpu_storage = [weakref.ref(slot.untyped_storage()) for slot in offloader.gpu_slots]
    # Validation succeeded. Truncating now makes the background read fail
    # while it holds a view into a pinned staging slot.
    (tmp_path / "weights.bin").write_bytes(b"")
    with pytest.raises(EOFError) as error:
        with offloader.run(), offloader.layer(0):
            pass
    gc.collect()
    assert error.value.__traceback__ is not None
    assert all(ref() is None for ref in cpu_storage + gpu_storage)
    assert not offloader.cpu_slots and not offloader.gpu_slots
    assert not offloader.handles and not offloader.futures
    assert offloader.executor is None and offloader.copy_stream is None
    assert all(layer.weight is original for layer, original in zip(model.blocks, original_weights))


@pytest.mark.cpu
def test_minimax_h3_rejects_submodule_offload_with_file_backed_offload(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    config = OmniDiffusionConfig(
        num_gpus=1,
        enforce_eager=True,
        enable_submodule_offload=True,
        additional_config={"minimax_h3_file_backed_offload": True},
    )
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(pipeline_module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))

    with pytest.raises(ValueError, match="file-backed offload cannot be combined with other weight management modes"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


def test_minimax_h3_rejects_cache_dit_with_file_backed_offload():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.models.minimax_h3.time_request import MINIMAX_H3_SHAPE_PLANNER
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.errors import OmniClientError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

    pipeline = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.load_text_encoder = False
    pipeline.load_vae_encoder = False
    pipeline.partition = "fl2va"
    pipeline.supported_tasks = frozenset({"t2va"})
    pipeline.default_video_shift = 12.0
    pipeline.default_audio_shift = 3.0
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(step_execution=False, diffusion_attention_schedule=None)
    pipeline._file_backed_offload = True
    pipeline._quality_policy = Mock()
    pipeline._quality_policy.resolve.return_value = SimpleNamespace(cache_dit=object())
    pipeline._cache_dit_runtime = Mock()
    pipeline.diffuse = Mock()
    pipeline.decode = Mock()

    conditioning = MiniMaxH3EncoderConditioning(
        hidden_states=torch.ones(1, 5120, dtype=torch.bfloat16),
        token_tags=torch.ones(1, dtype=torch.int64),
        task="t2va",
        height=768,
        width=1344,
        num_frames=124,
        latent_t=MINIMAX_H3_SHAPE_PLANNER.video_latent_t(124),
        audio_t=MINIMAX_H3_SHAPE_PLANNER.audio_latent_t(124 / 24),
    )
    prompt = {
        "prompt": "file-backed Cache-DiT conflict",
        "additional_information": {"encoder_output": conditioning.to_omni_payload()},
    }
    sampling = OmniDiffusionSamplingParams(
        quality="high",
        width=1344,
        height=768,
        fps=24,
        num_frames=124,
        num_inference_steps=50,
        extra_args={"task": "t2va", "aspect_ratio": "16:9"},
    )
    batch = DiffusionRequestBatch(
        [OmniDiffusionRequest(prompt=prompt, sampling_params=sampling, request_id="file-backed-cache-dit")]
    )

    with pytest.raises(OmniClientError, match="Cache-DiT cannot be combined with file-backed offload"):
        pipeline.forward(batch)

    pipeline._cache_dit_runtime.prepare.assert_not_called()
    pipeline.diffuse.assert_not_called()


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("checkpoint_name", ["blocks.0.weight", "unrelated.weight"])
def test_minimax_h3_prepares_deferred_weights_for_standard_loader(tmp_path, device, checkpoint_name):
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = device
    pipeline._vdn = pipeline._fasth3 = pipeline._regenerate = pipeline._fasth3_checkpoint = None
    pipeline.transformer = nn.Module()
    block = nn.Linear(8, 8, bias=False, device="meta", dtype=torch.bfloat16)
    block.quant_method = UnquantizedLinearMethod()
    pipeline.transformer.blocks = nn.ModuleList([block])
    pipeline.weights_sources = [
        DiffusersPipelineLoader.ComponentSource(
            model_or_path=str(tmp_path), subfolder=None, revision=None, prefix="transformer."
        )
    ]
    shard = "model.safetensors"
    save_file({checkpoint_name: torch.ones((8, 8), dtype=torch.bfloat16)}, tmp_path / shard)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {checkpoint_name: shard}}), encoding="utf-8")

    if checkpoint_name == "unrelated.weight":
        with pytest.raises(ValueError, match=r"DiT checkpoint does not cover tensor: blocks\.0\.weight"):
            pipeline.prepare_file_backed_offload()
        assert pipeline.weights_sources[0].prefix == "transformer."
        return

    pipeline.prepare_file_backed_offload()

    loader = object.__new__(DiffusersPipelineLoader)
    loader.od_config = SimpleNamespace(lora_application="runtime")
    assert pipeline.weights_sources == []
    loader.load_weights(pipeline)
    loader._process_weights_after_loading(pipeline, device)
    assert block.weight.is_meta


def _offload_config(**overrides):
    """The fields ``resolve_offload`` reads, without building a diffusion config."""
    from types import SimpleNamespace

    values = {
        "diffusion_offload_config": None,
        "enable_cpu_offload": False,
        "enable_layerwise_offload": False,
        "enable_distributed_layerwise_offload": False,
        "enable_submodule_offload": False,
        "dlo_resident_layers": 0,
        "dlo_use_allgather": True,
        "pin_cpu_memory": True,
        "host_weight_runtime_mode": "disabled",
        "weight_transfer_config": None,
        "weight_sharing": None,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "cache_backend": None,
        "enable_prompt_embed_cache": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_file_backed_switch_selects_the_shared_offload_chain():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.offloader.config import (
        DIT_COMPONENT,
        TEXT_ENCODER_COMPONENT,
        DLOTransfer,
        OffloadStrategy,
        resolve_offload,
    )

    config = _offload_config()
    resolved = MiniMaxH3Pipeline._adopt_file_backed_offload(config)

    assert resolved is resolve_offload(config)
    assert resolved.strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE
    assert resolved.components == frozenset({DIT_COMPONENT, TEXT_ENCODER_COMPONENT})
    assert all(resolved.transfers[name] is DLOTransfer.RANK_LOCAL for name in resolved.components)
    assert resolved.resident_layers == 1


def test_adoption_replaces_a_policy_already_resolved_by_the_guard():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload_strategy

    config = _offload_config()
    assert resolve_offload_strategy(config) is OffloadStrategy.NONE

    MiniMaxH3Pipeline._adopt_file_backed_offload(config)

    assert resolve_offload_strategy(config) is OffloadStrategy.DISTRIBUTED_LAYER_WISE


def test_adopted_selection_keeps_the_encoder_in_the_checkpoint_mmap_plan():
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.diffusion.offloader.config import TEXT_ENCODER_COMPONENT
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules
    from vllm_omni.diffusion.offloader.offload_plan import BackingKind

    config = _offload_config()
    resolved = MiniMaxH3Pipeline._adopt_file_backed_offload(config)
    plan = MiniMaxH3Pipeline._offload_plan
    encoder = nn.Identity()
    modules = PipelineModules(
        dits=[],
        dit_names=[],
        encoders=[encoder],
        encoder_names=["text_encoder"],
        vaes=[],
        vae_names=[],
    )

    selected = DiffusersPipelineLoader._mmap_encoder_modules(
        modules,
        plan,
        selected=resolved.offloads(TEXT_ENCODER_COMPONENT),
        use_hsdp=False,
        dp_size=1,
        uses_allgather=resolved.uses_allgather(TEXT_ENCODER_COMPONENT),
    )

    assert selected == (("text_encoder", encoder),)
    assert plan.component_backing[TEXT_ENCODER_COMPONENT] is BackingKind.CHECKPOINT_MMAP
    assert TEXT_ENCODER_COMPONENT in plan.one_shot_component_paths


def test_transformerless_adoption_is_rejected():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    config = _offload_config()
    with pytest.raises(ValueError, match="requires the local transformer"):
        MiniMaxH3Pipeline._adopt_file_backed_offload(config, load_transformer=False)
