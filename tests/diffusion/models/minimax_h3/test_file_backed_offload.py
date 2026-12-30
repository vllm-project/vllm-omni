# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise file-backed staging with asynchronous device transfers."""

import gc
import hashlib
import json
import weakref
from concurrent.futures import wait
from itertools import count
from types import SimpleNamespace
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


@pytest.fixture
def tiny_h3_partition(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    class TinyDiT(nn.Module):
        _layerwise_offload_blocks_attrs = ["blocks"]

        def __init__(self, *args, **kwargs):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16) for _ in range(3)])

    def make_encoder(*args, **kwargs):
        encoder = nn.Module()
        encoder.vision = nn.Module()
        encoder.vision.blocks = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16) for _ in range(2)])
        encoder.text_model = nn.Module()
        encoder.text_model.layers = nn.ModuleList([nn.Linear(4, 4, dtype=torch.bfloat16) for _ in range(2)])
        entries = [{"runtime_name": name} for name, _ in encoder.named_parameters()]
        encoder.enable_block_offload = MagicMock(return_value=SimpleNamespace(entries=entries))
        encoder.set_omni_component_cache = MagicMock()
        encoder.load_to_device = MagicMock()
        encoder.offload_to_cpu = MagicMock()
        return encoder

    partition = tmp_path / "FL2VA"
    partition.mkdir()
    (partition / "model_index.json").write_text('{"_minimax_h3": {"partition": "fl2va"}}')
    (partition / "text_encoder").mkdir()
    (partition / "text_encoder" / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    monkeypatch.setattr(module, "get_local_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True, is_npu=lambda: False))
    monkeypatch.setattr(module, "MiniMaxH3DiTModel", TinyDiT)
    monkeypatch.setattr(module, "MiniMaxH3Qwen3VLEncoder", make_encoder)
    monkeypatch.setattr(module, "MiniMaxH3VideoVAE", MagicMock())
    monkeypatch.setattr(module, "MiniMaxH3AudioVAE", MagicMock())
    monkeypatch.setattr(module.Qwen2TokenizerFast, "from_pretrained", MagicMock())
    monkeypatch.setattr(module.Qwen3VLProcessor, "from_pretrained", MagicMock())
    return partition


@pytest.fixture
def rank_local_components():
    return {
        "mode": "layer",
        "components": ["dit", "text_encoder"],
        "layer_options": {
            "dit": {"weight_transfer": "rank-local", "resident_layers": 1},
            "text_encoder": {"weight_transfer": "rank-local"},
        },
    }


@pytest.mark.cpu
def test_minimax_h3_rank_local_dlo_preserves_dit_source_and_encoder_ownership(tiny_h3_partition, rank_local_components):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.diffusion.offloader import OffloadConfig, resolve_offload_plan

    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        diffusion_offload_config=rank_local_components,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config)
    assert pipeline._requires_checkpoint_mmap
    assert [source.prefix for source in pipeline.weights_sources] == ["transformer.", "text_encoder."]
    assert all(param.is_meta for param in pipeline.parameters())
    assert not hasattr(pipeline, "_file_backed_dit")
    assert pipeline.video_vae is pipeline.audio_vae is None
    media = SimpleNamespace(images=[], videos=[torch.zeros((1, 32, 32, 3))])
    assert pipeline._predict_visual_condition_shapes(media) == ()
    assert len(pipeline._file_backed_vae_factories) == 2
    module.MiniMaxH3VideoVAE.assert_not_called()
    module.MiniMaxH3AudioVAE.assert_not_called()
    pipeline.text_encoder.enable_block_offload.assert_not_called()
    plan = resolve_offload_plan(pipeline, OffloadConfig.from_od_config(config))
    blocks = tuple(pipeline.transformer.blocks)
    assert plan.dits[0].stacks[0].resident == blocks[:1]
    assert plan.dits[0].stacks[0].streaming == blocks[1:]
    assert plan.encoders[0].one_shot and plan.encoders[0].stacks
    assert not plan.vaes


@pytest.mark.cpu
def test_rank_local_dlo_preserves_staged_vae_dtype_and_profiling(tiny_h3_partition, rank_local_components, monkeypatch):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module
    from vllm_omni.diffusion.profiler import diffusion_pipeline_profiler as profiler
    from vllm_omni.metrics.utils import extract_diffusion_vae_decode_ms

    class Decoder(nn.Module):
        def decode_latent(self, latent):
            return latent

    def make_decoder(*args, **kwargs):
        assert torch.get_default_dtype() == config.dtype
        return Decoder()

    module.MiniMaxH3VideoVAE.side_effect = make_decoder
    module.MiniMaxH3AudioVAE.side_effect = make_decoder
    monkeypatch.setattr(profiler, "_sync_if_useful", lambda: None)
    monkeypatch.setattr(profiler, "time", SimpleNamespace(perf_counter=count().__next__))
    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        dtype=torch.bfloat16,
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        diffusion_offload_config=rank_local_components,
        enable_diffusion_pipeline_profiler=True,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config)
    monkeypatch.setattr(pipeline, "_release_stage_cache", lambda: None)
    latent = torch.zeros(1)
    for expected_seconds in (1, 2):
        with pipeline._file_backed_vaes():
            assert torch.get_default_dtype() == latent.dtype
            video, audio = weakref.ref(pipeline.video_vae), weakref.ref(pipeline.audio_vae)
            pipeline.video_vae.decode_latent(latent)
            pipeline.audio_vae.decode_latent(latent)

        assert video() is audio() is None
        assert pipeline.stage_durations == {
            "MiniMaxH3Pipeline.video_vae.decode_latent": expected_seconds,
            "MiniMaxH3Pipeline.audio_vae.decode_latent": expected_seconds,
        }
        assert extract_diffusion_vae_decode_ms(pipeline) == 2000 * expected_seconds


@pytest.mark.cpu
@pytest.mark.parametrize("compact", [True, False])
def test_rank_local_dlo_dit_only_keeps_encoder_and_vae_loading(tiny_h3_partition, compact, rank_local_components):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    rank_local_components["components"] = ["dit"]
    del rank_local_components["layer_options"]["text_encoder"]
    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        enable_distributed_layerwise_offload=not compact,
        dlo_use_allgather=compact,
        diffusion_offload_config=rank_local_components if compact else None,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config)
    assert all(p.is_meta for p in pipeline.transformer.parameters())
    assert not any(p.is_meta for p in pipeline.text_encoder.parameters())
    assert pipeline.video_vae is module.MiniMaxH3VideoVAE.return_value
    assert pipeline.audio_vae is module.MiniMaxH3AudioVAE.return_value


@pytest.mark.cpu
@pytest.mark.parametrize("file_backed", [False, True])
def test_rank_local_dlo_partial_plan_keeps_mapped_dit(
    tiny_h3_partition, monkeypatch, file_backed, rank_local_components
):
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.model_loader import diffusers_loader
    from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, HostWeightPlanResult
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=True,
        diffusion_offload_config=None if file_backed else rank_local_components,
        additional_config={"minimax_h3_file_backed_offload": file_backed},
    )
    pipeline = MiniMaxH3Pipeline(od_config=config)
    dit = pipeline.transformer
    encoder = pipeline.text_encoder
    cache = pipeline._dlo_component_cache
    assert cache is not None
    encoder.set_omni_component_cache.assert_called_once_with(cache)
    assert all(p.is_meta for p in encoder.parameters())
    loader = diffusers_loader.DiffusersPipelineLoader(LoadConfig(), config)
    plan = HostWeightPlan(
        backing_kind="checkpoint_mmap", bindings={}, planned_source_prefixes=frozenset({"transformer."})
    )

    def load_encoder(model, *, sources, planned_weights):
        assert [source.prefix for source in sources] == ["text_encoder."]
        for param in model.text_encoder.parameters():
            assert param.device.type == "cpu"
            param.data.copy_(torch.full(param.shape, 7.0, dtype=torch.float32))

    monkeypatch.setattr(loader, "_init_from_load_format", lambda *args, **kwargs: pipeline)
    monkeypatch.setattr(
        diffusers_loader,
        "build_checkpoint_mmap_plan",
        lambda *args, **kwargs: HostWeightPlanResult(plan, "encoder dtype mismatch"),
    )
    monkeypatch.setattr(loader, "load_weights", load_encoder)
    monkeypatch.setattr(loader, "_apply_skip_softmax_calibration", lambda model: None)
    if file_backed:
        with pytest.raises(RuntimeError, match="encoder dtype mismatch"):
            loader.load_model(load_device="cpu")
        return
    model = loader.load_model(load_device="cpu")
    assert loader.take_host_weight_plan() is plan
    assert model.transformer is dit and all(p.is_meta for p in dit.parameters())
    assert model.text_encoder is not encoder
    model.text_encoder.set_omni_component_cache.assert_called_once_with(cache)
    for param in model.text_encoder.parameters():
        torch.testing.assert_close(param, torch.full(param.shape, 7.0, dtype=torch.bfloat16))


@pytest.mark.cpu
@pytest.mark.parametrize("remote_component", ["video_vae", "audio_vae"])
def test_minimax_h3_rank_local_dlo_checks_vae_trust_before_deferring_load(
    tiny_h3_partition, remote_component, rank_local_components
):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    for name in ("video_vae", "audio_vae"):
        path = tiny_h3_partition / name
        path.mkdir()
        metadata = {"latent_channels": 1, "latents_mean": [0.0], "latents_std": [1.0]}
        if name == remote_component:
            metadata["auto_map"] = {"AutoModel": "modeling_vae.VAE"}
        (path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        trust_remote_code=False,
        diffusion_offload_config=rank_local_components,
    )
    with pytest.raises(ValueError, match=rf"{remote_component}.*--trust-remote-code"):
        module.MiniMaxH3Pipeline(od_config=config)
    module.MiniMaxH3VideoVAE.assert_not_called()
    module.MiniMaxH3AudioVAE.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("allgather", "init_kwargs"),
    [(True, {}), (False, {"force_canonical_load": True})],
)
def test_minimax_h3_standard_component_loading(tiny_h3_partition, allgather, init_kwargs):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    config = OmniDiffusionConfig(
        model=str(tiny_h3_partition.parent),
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=allgather,
    )
    pipeline = module.MiniMaxH3Pipeline(od_config=config, **init_kwargs)
    assert [source.prefix for source in pipeline.weights_sources] == ["transformer.", "text_encoder."]
    assert not any(param.is_meta for param in pipeline.parameters())
    pipeline.text_encoder.enable_block_offload.assert_not_called()
    assert pipeline.video_vae is module.MiniMaxH3VideoVAE.return_value
    assert pipeline.audio_vae is module.MiniMaxH3AudioVAE.return_value


@pytest.mark.cpu
def test_minimax_h3_yields_dlo_step_cache_and_releases_it_on_failure():
    from vllm_omni.diffusion.models.minimax_h3 import MiniMaxH3Pipeline

    pipeline = object.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    controller = MagicMock()
    pipeline._dlo_residency_controller = controller
    with pytest.raises(RuntimeError, match="denoise failed"), pipeline._resident_dit_layers_on_device() as cache:
        assert cache is controller.load_resident_layers.return_value
        raise RuntimeError("denoise failed")
    controller.offload_resident_layers.assert_called_once_with()
