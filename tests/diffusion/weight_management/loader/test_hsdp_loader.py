# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified HSDP reuses real FSDP storage and preserves constructor buffers."""

import gc
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.distributed.tensor import DTensor
from vllm.utils.network_utils import get_file_store_init_method

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion.distributed import hsdp as hsdp_core
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import FinalizeError, PlanningError, WriteError
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class DiT(nn.Module):
    """A sharded block with nonzero persistent and transient constructor buffers."""

    _hsdp_shard_conditions = [lambda name, module: name == "block"]

    def __init__(self):
        """Construct only logical parameters and ordinary initialized CPU buffers."""
        super().__init__()
        self.block = nn.Linear(4, 4, bias=False)
        self.block.alias = self.block.weight
        self.root_weight = nn.Parameter(torch.empty(2))
        self.register_buffer("rope", torch.tensor([3.0, 7.0]))
        self.register_buffer("rope_alias", self.rope)
        self.register_buffer("scratch", torch.tensor([11.0]), persistent=False)

    def load_weights(self, weights):
        """Copy source tensors while retaining defaults for absent constructor buffers."""
        targets = dict(self.named_parameters()) | dict(self.named_buffers())
        for name, tensor in weights:
            targets[name].data.copy_(tensor)

    def post_load_weights(self):
        """Reject the legacy post-hook path."""
        raise AssertionError("unified HSDP must not run legacy post-load hooks")


class Pipeline(nn.Module):
    """Expose a nested DiT discovery declaration and a shared native weight source."""

    _dit_modules = ["transformer", "transformer.block"]
    _encoder_modules: list[str] = []
    _vae_modules: list[str] = []
    _resident_modules: list[str] = []

    def __init__(self, root):
        """Declare ownership independently from HSDP's outermost sharding roots."""
        super().__init__()
        self.transformer = DiT()
        declare_components(
            self,
            (
                ComponentDecl("body", "dit", "transformer"),
                ComponentDecl("nested", "dit", "transformer.block"),
            ),
        )
        declare_weights(self.transformer, sources=WeightSource(str(root), files=("model.safetensors",)))


class NoHostStorage:
    """Ensure managed HSDP bytes never acquire host-manager storage."""

    def __init__(self):
        """Retain the actual handoff for manifest assertions."""
        self.manifest = None

    def note_written(self, name):
        """Reject all HWM write credit for HSDP tensors."""
        pytest.fail(f"HSDP tensor reached host manager: {name}")

    def seal(self, manifest):
        """Accept only truthful HSDP residency."""
        assert {entry.residency for entry in manifest.entries} == {"hsdp"}
        self.manifest = manifest


@pytest.fixture
def hsdp_loader(tmp_path, monkeypatch):
    """Use real single-rank Gloo FSDP with Loader construction and native reading."""
    initialized = not dist.is_initialized()
    if initialized:
        dist.init_process_group("gloo", rank=0, world_size=1, init_method=get_file_store_init_method())
    monkeypatch.setattr(hsdp_core, "get_world_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(hsdp_core, "current_omni_platform", SimpleNamespace(device_type="cpu"))
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        dtype=torch.float32,
        quantization_config=None,
        lora_path=None,
        hsdp_weight_load_strategy="full",
        num_weight_load_threads=1,
        model_class_name="TinyHSDP",
        enable_prompt_embed_cache=False,
        parallel_config=SimpleNamespace(
            use_hsdp=True, hsdp_replicate_size=1, hsdp_shard_size=1, tensor_parallel_size=1, data_parallel_size=1
        ),
    )
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config))
    monkeypatch.setattr(loader, "_construct", lambda: Pipeline(tmp_path))
    values = {"block.weight": torch.arange(16.0).reshape(4, 4), "root_weight": torch.tensor([13.0, 17.0])}
    save_file(values, tmp_path / "model.safetensors")
    try:
        yield loader, values
    finally:
        loader.close()
        clear_process_weight_backend(owner=owner)
        if initialized:
            dist.destroy_process_group()
        gc.collect()


def test_outermost_hsdp_facts_exclude_host_and_offload(hsdp_loader):
    """All owned descendants of the outermost DiT have HSDP placement before loading."""
    loader, _ = hsdp_loader
    model, catalog = loader.build_structure()
    assert set(catalog.entries) == {"body", "nested"}
    assert all(entry.hsdp_managed for entry in catalog.entries.values())
    plan = UnifiedOffloader(loader.ctx).plan(catalog, topology(fs=1), None)
    assert all(not component.fully_resident for component in plan.components.values())
    assert not plan.host_request().units
    assert all(
        plan.placement(tensor.name).residency == "hsdp"
        for entry in catalog.entries.values()
        for tensor in entry.tensors
    )
    policy = parse_policy_choice(None, {"components": {"body": {"mode": "module"}}}, host=HostPolicy(True, 0))
    with pytest.raises(PlanningError):
        UnifiedOffloader(loader.ctx).plan(catalog, topology(fs=1), policy)


@pytest.mark.parametrize("default_writer", [False, True])
def test_full_hsdp_native_load_preserves_buffers_and_final_logical_manifest(hsdp_loader, monkeypatch, default_writer):
    """Actual FSDP shards contain native values and retain initialized buffers and aliases."""
    loader, values = hsdp_loader
    if default_writer:
        monkeypatch.setattr(DiT, "load_weights", None)
    model, catalog = loader.build_structure()
    rope, scratch = model.transformer.rope, model.transformer.scratch
    loader.preflight(catalog, None)
    storage = NoHostStorage()
    monkeypatch.setattr(nn.Module, "to_empty", lambda *args, **kwargs: pytest.fail("HSDP used to_empty"))
    loader.write(model, storage, SimpleNamespace(target=lambda name: None))
    assert model.transformer.block.weight.device.type == "cpu"
    assert not isinstance(model.transformer.block.weight, DTensor)
    final = loader.finalize(model, storage)
    for name, expected in values.items():
        actual = dict(model.transformer.named_parameters())[name]
        assert isinstance(actual, DTensor)
        assert torch.equal(actual.to_local(), expected)
        entry = next(entry for entry in final.entries if entry.name == "transformer." + name)
        assert entry.shape == tuple(expected.shape) and entry.residency == "hsdp" and entry.storage_key is None
        assert final.live(entry.name)[0] is actual
    assert model.transformer.block.alias is model.transformer.block.weight
    assert model.transformer.rope is rope is model.transformer.rope_alias
    assert model.transformer.scratch is scratch
    assert torch.equal(rope, torch.tensor([3.0, 7.0])) and torch.equal(scratch, torch.tensor([11.0]))
    assert loader.ctx.memory_pools.events[-2:] == ["weights:enter", "weights:exit"]
    loader.close()
    torch.testing.assert_close(model.transformer.block(torch.eye(4)), values["block.weight"].T)


def test_hsdp_rejects_host_targets_before_writing(hsdp_loader):
    """HSDP remains outside HWM even when a transaction offers a host tensor."""
    loader, _ = hsdp_loader
    model, catalog = loader.build_structure()
    loader.preflight(catalog, None)
    with pytest.raises(WriteError, match="host-manager"):
        loader.write(model, NoHostStorage(), SimpleNamespace(target=lambda name: torch.empty(2)))
    assert model.transformer.block.weight.is_meta


def test_hsdp_sharding_failure_preserves_primary_error_and_meta_rollback(hsdp_loader, monkeypatch):
    """Failure during final sharding does not mask its cause or retain loaded bindings."""
    loader, _ = hsdp_loader
    model, catalog = loader.build_structure()
    loader.preflight(catalog, None)
    storage = NoHostStorage()
    loader.write(model, storage, SimpleNamespace(target=lambda name: None))

    def fail(*args, **kwargs):
        """Fail at the real sharding boundary before it installs FSDP state."""
        raise RuntimeError("primary sharding failure")

    monkeypatch.setattr(hsdp_core, "apply_hsdp_to_model", fail)
    with pytest.raises(FinalizeError) as error:
        loader.finalize(model, storage)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "primary sharding failure"
    assert model.transformer.block.weight.is_meta
    assert storage.manifest is None
