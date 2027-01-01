# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.cache.prompt_embed_cache import install_prompt_embed_cache
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaInput
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import PreparedEncoderInputs

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def prepared_inputs():
    return PreparedEncoderInputs(
        images=[],
        qwen_videos=[],
        prompt="test",
        media=MiniMaxH3EncoderMediaInput(task="fl2va", height=16, width=16, num_frames=1, latent_t=1, audio_t=1),
        condition_labels=[],
        video_timestamps=[],
    )


@pytest.mark.parametrize("component", ["transformer", "text_encoder"])
def test_tp1_unified_encoder_peer_only_runs_for_encoder_allgather(monkeypatch, component):
    from vllm_omni.diffusion.models.minimax_h3.unified_build import encoder_uses_allgather

    config = SimpleNamespace(
        diffusion_offload_policy={"components": {component: {"mode": "layer", "weight_transfer": "allgather"}}}
    )
    model = object.__new__(h3.MiniMaxH3Pipeline)
    nn.Module.__init__(model)
    model._unified_weights = True
    model._encoder_allgather = encoder_uses_allgather(config)
    model.text_encoder_tp_size = 1
    model.device = torch.device("cpu")
    model._distribute_encode_inputs = Mock(return_value=torch.tensor([1]))
    model._encode_text_hidden = Mock()
    monkeypatch.setattr(h3, "_dit_cpu_rank_world", lambda: (None, 1, 2))
    monkeypatch.setattr(h3, "_broadcast_rank0_result", lambda result, error: result)
    monkeypatch.setattr(h3, "_publish_any_rank_exception", lambda error: None)
    outputs = (torch.ones(1, 2), torch.zeros(1))
    monkeypatch.setattr(h3, "_broadcast_tensor", Mock(side_effect=outputs))
    assert model.encode_prompt(None) == outputs
    expected = int(component == "text_encoder")
    assert model._distribute_encode_inputs.call_count == model._encode_text_hidden.call_count == expected


def test_unified_prepares_before_prompt_cache(monkeypatch):
    model = object.__new__(h3.MiniMaxH3Pipeline)
    nn.Module.__init__(model)
    model._unified_weights = True
    model.device = torch.device("cpu")
    model.text_encoder_tp_size = 1
    model.text_encoder_group = SimpleNamespace(world_size=1, rank_in_group=0)
    model.processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=1))
    model.tokenizer = object()
    ids, tags = torch.tensor([1, 2]), torch.tensor([0, 1])
    monkeypatch.setattr(h3, "_dit_rank_world", lambda: (None, 0, 1))
    monkeypatch.setattr(h3, "_broadcast_tensor", lambda value, **kwargs: value)
    monkeypatch.setattr(h3, "build_minimax_h3_presentation", lambda *args, **kwargs: (ids, tags))
    encode = Mock(return_value=torch.ones(2, 4, dtype=torch.bfloat16))
    model._encode_text_hidden = encode
    cache = install_prompt_embed_cache(model)
    for _ in range(2):
        hidden, actual_tags = model.encode_prompt(prepared_inputs())
        assert torch.equal(actual_tags, tags)
        assert hidden.shape == (2, 4)
    assert encode.call_count == 2
    assert cache.stats()["bypassed"] == 2
    assert cache.stats()["hits"] == 0


def _native_encoder(monkeypatch, group):
    from transformers import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig

    from vllm_omni.diffusion.models.minimax_h3 import encoder as native

    text = Qwen3VLTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [2, 1, 1]},
    )
    vision = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=1,
        num_position_embeddings=16,
        out_hidden_size=32,
        deepstack_visual_indexes=[0],
    )
    config = Qwen3VLConfig(
        text_config=text.to_dict(), vision_config=vision.to_dict(), image_token_id=64, video_token_id=65
    )
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(native, "MINIMAX_H3_QWEN3VL_HIDDEN_DIM", 32)
    model = native.MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=True, encoder_group=group)
    with torch.no_grad():
        generator = torch.Generator().manual_seed(123 + group.rank_in_group)
        vision_generator = torch.Generator().manual_seed(123)
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith("norm1.weight") or name.endswith("norm2.weight"):
                parameter.fill_(1)
            else:
                parameter.copy_(
                    torch.randn(
                        parameter.shape, generator=vision_generator if name.startswith("vision.") else generator
                    )
                    * 0.02
                )
    for layer in model.modules():
        if hasattr(layer, "quant_method"):
            layer.cpu_linear = nn.functional.linear
    return model.eval()


def _commit_native(monkeypatch, model, catalog, ctx, topo, plan, groups):
    from contextlib import nullcontext
    from dataclasses import replace

    from tests.diffusion.weight_management.offload.conftest import FinalEntry, FinalManifest
    from tests.diffusion.weight_management.offload.test_ring_allgather_multiproc import Event, Stream
    from vllm_omni.diffusion.weight_management.host.election import ElectionRecord, ElectionResources
    from vllm_omni.diffusion.weight_management.host.layout import build_layout
    from vllm_omni.diffusion.weight_management.host.share import SharePlan
    from vllm_omni.diffusion.weight_management.host.storage import CompositeHostStorage
    from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
    from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
    from vllm_omni.diffusion.weight_management.offload import ring, runtime, transaction, transfer, transport
    from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader

    plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=1024))
    plan.bind_groups(groups)
    layout = build_layout(plan.host_request(), expected_manifest(catalog))
    layout.bind_groups(groups)
    world = ctx.world_size
    sharing = SharePlan("0" * 32, False, (), (None,) * world, (None,) * world)
    elections = tuple(
        ElectionRecord(rank, "private", None, None, None, None, None, 2**40, layout.demand(), None)
        for rank in range(world)
    )
    storage = CompositeHostStorage(ctx, layout, topo, sharing, elections, "native", {}, "group", SysApi())
    storage.adopt_resources(ElectionResources())
    compute = Stream()
    platform = SimpleNamespace(
        Stream=Stream,
        Event=Event,
        stream=lambda stream: nullcontext(),
        current_stream=lambda: compute,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        get_free_memory=lambda device: 100_000_000,
        is_graph_capturing=lambda: False,
    )
    for module in (transaction, transfer, transport, ring, runtime):
        monkeypatch.setattr(module, "current_omni_platform", platform, raising=False)
    values = {name: value.detach().clone() for name, value in model.named_parameters()}
    tx = UnifiedOffloader(ctx).prepare_materialization(model, plan, storage)
    storage.connect_writer()
    entries, bindings = [], {}
    for name, decl in plan._tensors.items():
        parameter = model.get_parameter(name)
        target = tx.target(name)
        host = target is not None
        if target is None:
            target = values[name].clone()
        elif not target.is_meta:
            target.copy_(values[name])
        torch.utils.swap_tensors(parameter, nn.Parameter(target, requires_grad=parameter.requires_grad))
        if host:
            storage.note_written(name)
        bindings[name] = (parameter,)
        entries.append(
            FinalEntry(
                name,
                "text_encoder",
                decl.shape,
                decl.dtype,
                decl.stride,
                "host" if host else "device",
                name if host else None,
                decl.aliases,
            )
        )
    manifest = FinalManifest(tuple(entries), bindings)
    storage.seal(manifest)
    return tx.commit(manifest), plan, values


def _participation_worker(rank, world, dit_tp, te_tp, rendezvous, native_identity=False):
    from dataclasses import asdict, replace
    from datetime import timedelta

    import torch.distributed as dist

    from tests.diffusion.weight_management.fakes import make_startup_context
    from tests.helpers.distributed import configure_cpu_collective_worker
    from vllm_omni.diffusion.distributed import parallel_state as ps
    from vllm_omni.diffusion.models.minimax_h3.unified_build import declare_native_components
    from vllm_omni.diffusion.weight_management import group as grouping
    from vllm_omni.diffusion.weight_management.errors import PlanningError
    from vllm_omni.diffusion.weight_management.interfaces import RankFingerprints, Topology, WeightBackend
    from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
    from vllm_omni.diffusion.weight_management.loader.manifest import metadata_digest
    from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
    from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice
    from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

    configure_cpu_collective_worker()
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world, timeout=timedelta(seconds=45)
    )
    ps._WORLD = ps.init_world_group(list(range(world)), 0, "gloo")
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    runtime = None
    try:
        ps.initialize_model_parallel(
            tensor_parallel_size=dit_tp,
            sequence_parallel_size=world // dit_tp,
            ulysses_degree=world // dit_tp,
            backend="gloo",
        )
        te = ps.get_text_encoder_tp_group(te_tp)
        coordinate = grouping.read_rank_coordinates()
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(h3, "_dit_rank_world", lambda: (dist.group.WORLD, rank, world))
            monkeypatch.setattr(h3, "_dit_cpu_rank_world", lambda: (dist.group.WORLD, rank, world))
            model = object.__new__(h3.MiniMaxH3Pipeline)
            nn.Module.__init__(model)
            model._unified_weights = True
            model.device = torch.device("cpu")
            model.text_encoder_tp_size, model.text_encoder_group = te_tp, te
            model._encoder_allgather = True
            model.text_encoder = _native_encoder(monkeypatch, te)
            declare_native_components(model)
            catalog = build_catalog(model)
            shard = catalog.entries["text_encoder"].decl.shard_group
            coords = [None] * world
            dist.all_gather_object(coords, coordinate)
            topo = Topology("0" * 32, False, 0, world, (), tuple(coords))
            ctx = replace(make_startup_context(), rank=rank, world_size=world)
            ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
            policy = parse_policy_choice(
                None,
                {"components": {"text_encoder": {"mode": "layer", "weight_transfer": "allgather"}}},
                host=HostPolicy(False, 0),
            )
            if dit_tp == te_tp == 2 and rank in (1, 2):
                with pytest.raises(PlanningError, match="inconsistent shard coordinates"):
                    UnifiedOffloader(ctx).plan(catalog, topo, policy)
                return
            plan = UnifiedOffloader(ctx).plan(catalog, topo, policy)
            if world == dit_tp * te_tp:
                assert plan.units and all(unit.transport.value == "rank-local" for unit in plan.units.values())
                return
            identity = metadata_digest(
                {"tp": (coordinate.tp.size, coordinate.tp.rank), "ep": None, "shard_group": asdict(shard)}
            )
            identities = {"text_encoder": identity}
            if native_identity:
                from pathlib import Path

                from safetensors.torch import save_file

                from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
                from vllm_omni.diffusion.weight_management.loader.context import StructureContext
                from vllm_omni.diffusion.weight_management.loader.loader import _modules
                from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
                from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

                source = Path(rendezvous).parent / "native_encoder"
                if rank == 0:
                    source.mkdir()
                    save_file(
                        {name: value.detach().contiguous() for name, value in model.text_encoder.named_parameters()},
                        str(source / "model.safetensors"),
                    )
                dist.barrier()
                model.weights_sources = [
                    DiffusersPipelineLoader.ComponentSource(
                        model_or_path=str(source),
                        subfolder=None,
                        revision=None,
                        prefix="text_encoder.",
                        fall_back_to_pt=False,
                    )
                ]
                ctx.od_config.model = str(source)
                ctx.od_config.quantization_config = None
                ctx.od_config.revision = None
                ctx.od_config.dtype = torch.bfloat16
                reader = NativeReader(ctx, StructureContext().trap)
                monkeypatch.setattr(reader, "_read", Mock(side_effect=AssertionError("preflight payload read")))
                identities = reader.prepare(model, catalog, {}, _modules(model), expected_manifest(catalog))
                assert identities.keys() == {"text_encoder"}
                reader.close()
            fp = RankFingerprints(rank, identities, "local", {"text_encoder": "native"})
            fps = [None] * world
            dist.all_gather_object(fps, fp)
            payloads = tuple(grouping.Point1Payload(item, frozenset(), frozenset()) for item in fps)
            groups = grouping.create_allgather_groups(tuple(fps), payloads, backend="gloo")
            peers = next(item.ranks for item in groups["text_encoder"] if rank in item.ranks)
            expected_peers = tuple(range(world)) if world == 2 else tuple(range(rank % 2, world, 2))
            assert peers == expected_peers
            ids_cases = (
                torch.tensor([1, 2, 3]),
                torch.tensor([64, 64, 64, 64, 1]),
                torch.tensor([64, 64, 64, 64, 65, 65, 65, 65, 1]),
            )
            grid = torch.tensor([[1, 2, 2]])
            pixels = torch.arange(48).reshape(4, 12).to(torch.bfloat16) / 100
            vision_cases: tuple[dict[str, torch.Tensor], ...] = (
                {},
                {"pixel_values": pixels, "image_grid_thw": grid},
                {
                    "pixel_values": pixels,
                    "image_grid_thw": grid,
                    "pixel_values_videos": pixels + 1,
                    "video_grid_thw": grid,
                },
            )
            with torch.inference_mode():
                expected = [model.text_encoder(ids, **vision) for ids, vision in zip(ids_cases, vision_cases)]
            runtime, plan, values = _commit_native(monkeypatch, model, catalog, ctx, topo, plan, groups)
            observed = []
            handles = []
            for unit in plan.units.values():
                if unit.transport.value != "allgather":
                    continue
                root = model.get_submodule(unit.roots[0])

                from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

                class CheckBytes(ModelHook):
                    def __init__(self, unit):
                        self.unit = unit

                    def pre_forward(self, module, *args, **kwargs):
                        observed.append(self.unit.unit_id)
                        for name in self.unit.tensors:
                            assert torch.equal(model.get_parameter(name), values[name]), name
                        return args, kwargs

                registry = HookRegistry.get_or_create(root)
                registry.register_hook("native_test_bytes", CheckBytes(unit))
                handles.append(registry)
            model.tokenizer = object()

            class Processor:
                merge_size = 1

                def __call__(self, **kwargs):
                    assert rank == 0
                    if "images" in kwargs:
                        return {"pixel_values": pixels, "image_grid_thw": grid}
                    return {"pixel_values_videos": pixels + 1, "video_grid_thw": grid}

            model.processor = SimpleNamespace(image_processor=Processor(), video_processor=Processor())
            current = [0]

            def presentation(*args, **kwargs):
                assert rank == 0
                return ids_cases[current[0]], torch.arange(ids_cases[current[0]].numel())

            monkeypatch.setattr(h3, "build_minimax_h3_presentation", presentation)
            cache = install_prompt_embed_cache(model)
            ring_address = runtime._transfer.ring(next(iter(plan.rings))).buffer.data_ptr()
            for request_index in range(2):
                if request_index:
                    runtime.before_sleep()
                    runtime.after_wake()
                for index in (0, 0, 1, 2):
                    current[0] = index
                    prepared = prepared_inputs()
                    prepared = replace(
                        prepared,
                        images=[object()] if index else [],
                        qwen_videos=[(torch.zeros(1), None)] if index == 2 else [],
                    )
                    start = len(observed)
                    with runtime.execution(), runtime.grad_mode():
                        actual, tags = model.encode_prompt(prepared if rank == 0 else None)
                    assert torch.equal(actual, expected[index])
                    assert torch.equal(tags, torch.arange(ids_cases[index].numel()))
                    assert len(observed) > start
                    assert runtime._transfer.ring(next(iter(plan.rings))).buffer.data_ptr() == ring_address
                    sequence = [item for item in observed[start:] if "/block/" in item]
                    gathered = [None] * world
                    dist.all_gather_object(gathered, sequence)
                    assert all(value == sequence for value in gathered)
            assert cache.stats()["hits"] == 0 and cache.stats()["bypassed"] == (8 if rank == 0 else 0)
            calls = len(observed)
            monkeypatch.setattr(h3, "build_minimax_h3_presentation", Mock(side_effect=ValueError("bad prepared input")))
            with pytest.raises(Exception, match="bad prepared input"):
                with runtime.execution(), runtime.grad_mode():
                    model.encode_prompt(prepared_inputs() if rank == 0 else None)
            assert len(observed) == calls
            from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaConditioning

            model.load_text_encoder = False
            model.load_vae_encoder = True
            model._fasth3 = model._vdn = None
            model.od_config = SimpleNamespace(step_execution=False)
            model._active_turbo_spec = model._active_native_spec = lambda sampling: None
            model._resolve_task = lambda *args, **kwargs: "fl2va"
            model._extract_text_conditioning = lambda raw: SimpleNamespace(
                hidden_states=torch.ones(2, 5120, dtype=torch.bfloat16), token_tags=torch.zeros(2, dtype=torch.long)
            )
            monkeypatch.setattr(h3, "prepare_encoder_inputs", lambda *args, **kwargs: prepared_inputs())
            model._encode_local_media = lambda media, reference_audio=None: MiniMaxH3EncoderMediaConditioning(
                task="fl2va", height=16, width=16, num_frames=1, latent_t=1, audio_t=1
            )
            with runtime.execution(), runtime.grad_mode():
                conditioning, windows = model._prepare_local_conditioning(
                    {"prompt": "external"}, SimpleNamespace(extra_args={}), require_external_text=True
                )
            assert conditioning.hidden_states.shape == (2, 5120) and windows is None
            assert len(observed) == calls and cache.stats()["bypassed"] == (9 if rank == 0 else 0)
            with pytest.raises(Exception, match="non-empty prompt"):
                with runtime.execution(), runtime.grad_mode():
                    model._prepare_local_conditioning({"prompt": ""}, SimpleNamespace(extra_args={}))
            assert len(observed) == calls
            for registry in handles:
                registry.remove_hook("native_test_bytes")
            runtime.close()
            runtime = None
    finally:
        if runtime is not None:
            runtime.close()
        clear_process_weight_backend(owner=owner)
        grouping.destroy_allgather_groups()
        ps.destroy_model_parallel()
        ps._WORLD.destroy()
        ps._WORLD = None
        dist.destroy_process_group()


@pytest.mark.parallel
@pytest.mark.parametrize("world,dit_tp,te_tp", [(2, 1, 1), (4, 2, 1), (4, 1, 2), (2, 1, 2), (4, 2, 2)])
def test_real_native_encoder_allgather(tmp_path, world, dit_tp, te_tp):
    from tests.helpers.distributed import start_collective_workers

    start_collective_workers(
        _participation_worker,
        args=(world, dit_tp, te_tp, str(tmp_path / "rendezvous")),
        nprocs=world,
        device_kind="cpu",
    )


@pytest.mark.parametrize("unified", [False, True])
def test_upscaler_placement_follows_owner(monkeypatch, unified):
    from vllm_omni.diffusion.models.minimax_h3 import latent_upscaler as upscale

    monkeypatch.setattr(upscale, "using_unified_weights", lambda: unified)

    class Resizer(nn.Module):
        temporal_kernel = 1

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, value, scale, target_size):
            return nn.functional.interpolate(value, scale_factor=(1, scale, scale), mode="nearest") * self.weight

    resizer = Resizer()
    movement = Mock(wraps=resizer.to)
    monkeypatch.setattr(resizer, "to", movement)
    model = upscale.MiniMaxH3LatentUpscaler(
        resizer, device=torch.device("cpu"), dtype=torch.float32, latents_mean=[1], latents_std=[2]
    )
    movement.reset_mock()
    value = torch.arange(4, dtype=torch.float32).reshape(1, 1, 1, 2, 2)
    target = upscale.MiniMaxH3LatentUpscaleTarget(latent_height=4, latent_width=4, scale=2)
    actual = model.upscale(value, target)
    assert torch.equal(actual, nn.functional.interpolate(value, size=(1, 4, 4), mode="nearest"))
    assert movement.call_count == (0 if unified else 2)


@pytest.mark.parametrize("mode", ["keep_steps", "later_windows", "continuation_prompts"])
def test_conditioning_callpaths_prepare_before_cache(monkeypatch, mode):
    from tests.diffusion.models.minimax_h3 import test_minimax_h3_continuation as continuation
    from tests.diffusion.models.minimax_h3 import test_minimax_h3_keep_steps as keep

    if mode == "keep_steps":
        model, _, _, _ = keep._local_pipeline(monkeypatch)
        request, sampling = {"prompt": "p"}, keep._local_sampling(keep_steps=2)
    else:
        model, _, _ = continuation._local_pipeline(monkeypatch, "fl2va")
        prompts = {"continuation_prompts": ["a", "b", "c", "d", "e", "f"]} if mode == "continuation_prompts" else {}
        request, sampling = continuation._local_request("fl2va", **prompts)
    model._unified_weights = True
    prepared = []

    encode = model.encode_prompt

    def record(value):
        prepared.append(value)
        return encode(value)

    monkeypatch.setattr(model, "encode_prompt", record)
    model._prepare_local_conditioning(request, sampling, request_context=None if mode == "keep_steps" else {})
    assert len(prepared) == (6 if mode == "continuation_prompts" else 2)
    if mode == "keep_steps":
        assert prepared[0].qwen_videos and not prepared[1].qwen_videos
    elif mode == "later_windows":
        assert not prepared[0].images and prepared[1].images
    else:
        assert [value.prompt for value in prepared] == ["a", "b", "c", "d", "e", "f"]


@pytest.mark.parallel
def test_native_source_fingerprints_drive_encoder_allgather(tmp_path):
    from tests.helpers.distributed import start_collective_workers

    start_collective_workers(
        _participation_worker, args=(2, 1, 1, str(tmp_path / "source-rendezvous"), True), nprocs=2, device_kind="cpu"
    )
