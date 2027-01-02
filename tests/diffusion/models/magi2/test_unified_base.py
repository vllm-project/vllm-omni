# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The released MAGI-2 checkpoint under unified host weight management."""

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.models.magi2.test_magi2_model import _checkpoint_dir, _inputs, _is_expert_bank, _oracle
from tests.diffusion.models.magi2.test_magi2_pipeline import _checkpoint_tree, _TopologyStub
from tests.diffusion.weight_management.loader.test_reader import context_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from tests.diffusion.weight_management.offload.test_planner import plan
from vllm_omni.diffusion.models.magi2 import ear_vae, modeling, pipeline
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.unified_build import (
    declare_base_components,
    declare_base_transformer,
    declare_text_weights,
)
from vllm_omni.diffusion.weight_management.backing import LogicalSlice
from vllm_omni.diffusion.weight_management.components import ComponentDecl, ShardGroupSpec, declare_components
from vllm_omni.diffusion.weight_management.interfaces import HostRequest, HostUnitRequest, WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload.hooks import install_hooks
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.policy import cached_policy, parse_unified_config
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


def _config(transfer):
    config = _TopologyStub()
    config.weight_backend = "unified"
    config.model_class_name = "Magi2VideoPipeline"
    components: dict[str, dict[str, object]] = {"text_encoder": {"mode": "module"}, "vae": {"mode": "module"}}
    if transfer == "hybrid":
        components["transformer"] = {"mode": "layer", "weight_transfer": "allgather", "units": ["dense"]}
        components["moe"] = {"mode": "layer", "weight_transfer": "rank-local", "units": ["banks"]}
    else:
        components["dit"] = {"mode": "layer", "weight_transfer": transfer}
    if transfer == "distributed-layerwise":
        config.diffusion_offload = transfer
    else:
        config.diffusion_offload_policy = {"components": components}
    parse_unified_config(config)
    return config


def test_base_sp_experts_require_rank_local_transfer():
    assert pipeline._validate_base_topology(_config("rank-local")) == (8, None)
    assert pipeline._validate_base_topology(_config("hybrid")) == (8, None)
    assert pipeline._validate_base_topology(_config("allgather")) == (8, None)
    assert pipeline._validate_base_topology(_config("distributed-layerwise")) == (8, None)


@pytest.mark.parametrize("key", ["transformer", "moe"])
def test_base_allgather_requires_both_explicit_groups(key):
    config = _config("hybrid")
    del config.diffusion_offload_policy["components"][key]["units"]
    parse_unified_config(config)
    with pytest.raises(ValueError, match="rank-local"):
        pipeline._validate_base_topology(config)


def _load(tmp_path, monkeypatch, construct, *, local=None):
    loader = UnifiedLoader(context_for(tmp_path))
    monkeypatch.setattr(loader, "_construct", construct)
    try:
        model, catalog = loader.build_structure()
        catalog.require_complete()
        placement = None
        if local is not None:
            names = tuple(tensor.name for tensor in catalog.entries[local].tensors)
            unit = HostUnitRequest(local, local, "local", names)
            placement = SimpleNamespace(units={}, host_request=lambda: HostRequest((unit,), {}, 0, 0, True))
        preflight = loader.preflight(catalog, placement)
        reader = preflight.reader_state
        reads: dict[str, tuple[torch.Size, int]] = {}
        record_read = reader._record_read

        def record(file, header, layout):
            reads[header.key] = (layout.shape, layout.storage_offset())
            record_read(file, header, layout)

        monkeypatch.setattr(reader, "_record_read", record)
        manifest = preflight.expected_manifest
        storage = Storage(manifest, {entry.name for entry in manifest.entries})
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        return model, catalog, reads, manifest.file_sources, preflight.content_identities
    finally:
        loader.close()


@pytest.mark.parametrize("transfer", ["rank-local", "hybrid"])
def test_base_unified_pipeline_reads_only_local_experts(tmp_path, monkeypatch, transfer):
    reference = _oracle()
    _checkpoint_tree(tmp_path)
    _checkpoint_dir(reference, tmp_path / "base")
    save_file({"mean": torch.zeros(64), "std": torch.ones(64)}, tmp_path / "base/audio_latent_stats.safetensors")
    group = Magi2ParallelGroup(None, 4, 1)
    config = _config(transfer)
    config.parallel_config.sequence_parallel_size = config.parallel_config.ulysses_degree = group.world_size
    config.parallel_config.ulysses_mode = "strict"
    config.parallel_config.ulysses_a2a_backend = "nccl"
    config.parallel_config.hsdp_data_parallel = False
    config.model = str(tmp_path)
    config.step_execution = config.streaming_output = False
    monkeypatch.setattr(pipeline, "MAGI2_CONFIG", reference.config)
    platform = SimpleNamespace(
        device_type="cuda", is_available=lambda: True, is_cuda=lambda: False, is_npu=lambda: False
    )
    monkeypatch.setattr(pipeline, "current_omni_platform", platform)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(pipeline, "get_magi2_replica_group", lambda _: group)
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: group)

    def unexpected_read(*args, **kwargs):
        pytest.fail("unified loading must not reopen the checkpoint for expert banks")

    monkeypatch.setattr(modeling.Magi2Transformer, "load_expert_weights", unexpected_read)
    owner = "moe" if transfer == "hybrid" else "transformer"
    model, catalog, reads, sources, identities = _load(
        tmp_path, monkeypatch, lambda: pipeline.Magi2VideoPipeline(config), local=owner
    )
    assert not model.weights_sources
    assert catalog.entries[owner].decl.shard_group == ShardGroupSpec("magi2_moe_heads", group.world_size, group.rank)
    assert set(sources) == {tensor.name for tensor in catalog.entries[owner].tensors}
    if transfer == "hybrid":
        assert catalog.entries["transformer"].decl.shard_group is None
        assert catalog.owner("transformer.block.layers.1.mlp.moe_mlp.W_gate_up") == "moe"
        assert catalog.owner("transformer.block.layers.1.attention.linear_qkv.weight") == "transformer"
    actual = model.transformer.state_dict()
    for name, weight in reference.state_dict().items():
        expected = weight
        if _is_expert_bank(name):
            expected = weight.chunk(group.world_size)[group.rank]
            source = sources["transformer." + name]
            assert source.length == expected.nbytes
            assert source.logical == LogicalSlice(
                tuple(weight.shape), expected.storage_offset() * weight.element_size()
            )
        assert reads[name] == (expected.shape, expected.storage_offset())
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)
    torch.testing.assert_close(model.transformer.pre_adapter.rope.bands, reference.pre_adapter.rope.bands)
    if transfer == "hybrid":
        group = Magi2ParallelGroup(None, group.world_size, 2)
        *_, peer = _load(tmp_path, monkeypatch, lambda: pipeline.Magi2VideoPipeline(config), local=owner)
        assert identities["transformer"] == peer["transformer"]
        assert identities["moe"] != peer["moe"]


@pytest.mark.parametrize("case", ["int4", "padded", "loader", "transform", "writer"])
def test_nonstandard_dit_keeps_native_writer(monkeypatch, case):
    model = pipeline.Magi2VideoPipeline.__new__(pipeline.Magi2VideoPipeline)
    nn.Module.__init__(model)
    dit = model.transformer = _oracle()
    if case == "int4":
        monkeypatch.setattr(dit, "int4_checkpoint", object())
    elif case == "padded":
        dit.layout = replace(dit.layout, sp=Magi2ParallelGroup(None, 3, 2))
    elif case == "writer":
        monkeypatch.setattr(dit, "load_weights", lambda weights: set())
    else:
        attribute = "weight_loader" if case == "loader" else "checkpoint_weight_transform"
        monkeypatch.setattr(next(dit.parameters()), attribute, lambda *args: None, raising=False)
    assert not declare_base_transformer(model, "base")


@pytest.mark.parametrize("transfer", ["hybrid", "allgather", "distributed-layerwise"])
def test_base_dense_and_expert_hooks_never_nest_across_rings(transfer):
    model = nn.Module()
    model.od_config = _config(transfer)
    model.transformer = _oracle()
    model.transformer.layout = replace(model.transformer.layout, sp=Magi2ParallelGroup(None, 8, 0))
    declare_base_components(model)
    placement, _ = plan(model, cached_policy(model.od_config), ranks=8)
    assert placement.components["transformer"].group_size == 8
    assert placement.components["moe"].resident_tensors == ()
    assert placement.components["moe"].weight_transfer is Transport.RANK_LOCAL
    assert set(placement.host_request().sharded) == {"transformer"}
    assert len(placement.components["transformer"].units) == 6
    assert len(placement.components["moe"].units) == 2
    for unit in placement.units.values():
        if unit.component == "moe":
            assert unit.transport is Transport.RANK_LOCAL
            assert any(_is_expert_bank(name) for name in unit.tensors)
        else:
            assert unit.transport is Transport.ALLGATHER
            assert not any(_is_expert_bank(name) for name in unit.tensors)

    model.transformer.layout = replace(model.transformer.layout, sp=Magi2ParallelGroup(None, 1, 0))

    class Recorder:
        def __init__(self):
            self.stack = []
            self.order = []

        def enter_unit(self, unit, path):
            if self.stack:
                assert self.stack[-1] == unit, path
            else:
                self.order.append(unit)
            self.stack.append(unit)

        def exit_unit(self, unit):
            assert self.stack.pop() == unit

    recorder = Recorder()
    restores: list[Callable[[], None]] = []
    with torch.no_grad():
        expected = model.transformer(*_inputs())
        try:
            install_hooks(model, placement, recorder, restores)
            actual = model.transformer(*_inputs())
        finally:
            for restore in reversed(restores):
                restore()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not recorder.stack
    for name, component in placement.components.items():
        assert tuple(unit for unit in recorder.order if placement.units[unit].component == name) == component.units


def test_unified_ear_vae_loads_original_weight_norm_and_audio_stats(tmp_path, monkeypatch):
    weights = tmp_path / ear_vae.Magi2EarVAE.weights_file
    weights.parent.mkdir()
    reference = nn.Sequential(nn.utils.weight_norm(nn.Conv1d(2, 3, 1)), ear_vae.ResidualUnit(3, 1))
    torch.save(reference.state_dict(), weights)
    stats = tmp_path / "audio_latent_stats.safetensors"
    mean, std = torch.arange(64).float(), torch.arange(1, 65).float()
    save_file({"mean": mean, "std": std}, stats)
    monkeypatch.setattr(
        ear_vae, "EAR_VAE", lambda: nn.Sequential(ear_vae.WNConv1d(2, 3, 1), ear_vae.ResidualUnit(3, 1))
    )

    def construct():
        model = nn.Module()
        model.audio_vae = ear_vae.Magi2EarVAE(tmp_path, stats)
        declare_components(model, [ComponentDecl("audio_vae", "vae", "audio_vae")])
        return model

    model, *_ = _load(tmp_path, monkeypatch, construct)
    waveform = torch.arange(8).float().reshape(1, 2, 4)
    torch.testing.assert_close(model.audio_vae.vae(waveform), reference(waveform), atol=0, rtol=0)
    torch.testing.assert_close(model.audio_vae.latent_mean, mean.view(1, 64, 1))
    torch.testing.assert_close(model.audio_vae.latent_std, std.view(1, 64, 1))


def test_unified_ear_vae_rejects_conflicting_aliases():
    unit = ear_vae.ResidualUnit(3, 1)
    weights = [("layers.0.alpha", torch.zeros(3)), ("layers.2.alpha", torch.ones(3))]
    with torch.no_grad(), pytest.raises(ValueError, match="Conflicting εar-VAE aliases"):
        ear_vae._write_ear_vae(unit, weights)


def test_nonowner_ear_vae_checks_shapes_without_reading_alias_payload():
    from vllm_omni.diffusion.weight_management.loader.reader import LazyTensor, _SlicePlan

    with torch.device("meta"):
        unit = ear_vae.ResidualUnit(3, 1)
        plan = _SlicePlan(torch.empty(3), None)
    source = LazyTensor(plan, lambda _: pytest.fail("non-owner read the checkpoint"))
    with torch.no_grad():
        ear_vae._write_ear_vae(unit, [("layers.0.alpha", source), ("layers.2.alpha", source)])
        with pytest.raises(ValueError, match="shape mismatch"):
            ear_vae._write_ear_vae(unit, [("layers.0.alpha", source), ("layers.2.alpha", source[:2])])


def test_layer_policy_respects_unpinned_video_output(monkeypatch):
    from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

    config = SimpleNamespace(
        weight_backend="unified",
        pin_cpu_memory=False,
        diffusion_offload_policy={"components": {"dit": {"mode": "layer"}}},
    )
    facts = execution_offload_facts(config)
    assert facts.enabled and not facts.pin_memory
    video = torch.zeros(3, 1, 1, 1)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    allocate = torch.empty

    def host_empty(*args, **kwargs):
        assert kwargs["pin_memory"] is False
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    pipeline._video_to_host(video, pin_memory=facts.pin_memory)


def test_base_recipe_text_tp_loads_only_rank_rows(tmp_path, monkeypatch):
    from transformers import PretrainedConfig

    from vllm_omni.diffusion.distributed.text_encoder_tp import shard_text_encoder

    config = _config("rank-local")
    config.parallel_config.text_encoder_tp_size = config.parallel_config.vae_patch_parallel_size = 8
    assert pipeline._validate_base_topology(config) == (8, None)
    group = SimpleNamespace(world_size=8, rank_in_group=5, ranks=list(range(8)))
    weight = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    bias = torch.arange(16, dtype=torch.float32)
    save_file({"model.proj.weight": weight, "model.proj.bias": bias}, tmp_path / "model.safetensors")

    def construct():
        model = nn.Module()
        encoder = model.text_encoder = nn.Module()
        encoder.config = PretrainedConfig(num_attention_heads=8, head_dim=2)
        encoder.config.base_model_tp_plan = {"proj": "rowwise"}
        encoder.proj = nn.Linear(4, 16, device="meta").requires_grad_(False)
        shard_text_encoder(encoder, group, gather_weights=True)
        shard = declare_text_weights(encoder, str(tmp_path), ())
        declare_components(model, [ComponentDecl("text_encoder", "text_encoder", "text_encoder", shard_group=shard)])
        return model

    model, catalog, reads, sources, _ = _load(tmp_path, monkeypatch, construct, local="text_encoder")
    assert sources["text_encoder.proj.weight"].logical == LogicalSlice(tuple(weight.shape), 40 * weight.element_size())
    assert sources["text_encoder.proj.bias"].logical == LogicalSlice(tuple(bias.shape), 10 * bias.element_size())
    assert reads == {"model.proj.weight": ((2, 4), 40), "model.proj.bias": ((2,), 10)}
    assert not hasattr(model.text_encoder.proj.weight, "weight_loader")
    assert catalog.entries["text_encoder"].decl.shard_group == ShardGroupSpec("magi2_text_tp", 8, 5)
    assert torch.equal(model.text_encoder.proj.weight, weight[10:12])
    assert torch.equal(model.text_encoder.proj.bias, bias[10:12])


@pytest.mark.parametrize("owner", [True, False])
def test_text_tp_stages_all_ranks_before_broadcast(monkeypatch, owner):
    from vllm_omni.diffusion.distributed import parallel_state

    calls: list[str] = []
    features = {"value": torch.tensor(42)}

    class Encoder(nn.Module):
        def prepare_features(self, prompt, groups):
            assert owner
            return features

        def encode_prepared(self, shared):
            return shared["value"]

    def broadcast(value, src):
        assert calls and src == 0
        assert value is (features if owner else None)
        return features

    group = SimpleNamespace(broadcast_tensor_dict=broadcast)
    monkeypatch.setattr(parallel_state, "get_text_encoder_tp_group", lambda _: group)
    monkeypatch.setattr(pipeline, "build_reference_groups", lambda *args, **kwargs: [])
    model = pipeline.Magi2VideoPipeline.__new__(pipeline.Magi2VideoPipeline)
    nn.Module.__init__(model)
    model._is_output_rank = owner
    model._encode_here = True
    model._text_encoder_tp = 8
    model.text_encoder = pipeline._UnifiedAuxiliary(Encoder())
    model.text_encoder.register_forward_pre_hook(lambda *_: calls.append("stage"))
    media = SimpleNamespace(images=[], videos=[], audios=[], spec=None, first_frame=False)
    assert model._parallel_text("prompt", media).item() == 42
