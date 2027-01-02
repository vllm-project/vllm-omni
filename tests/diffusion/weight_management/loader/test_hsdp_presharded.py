# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pre-sharded unified loading uses real FSDP storage and observed DCP writes."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.distributed.tensor import DTensor

from tests.diffusion.weight_management.loader import test_hsdp_loader as fixtures
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.weight_management.errors import ConstructionError, WriteError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
hsdp_loader = fixtures.hsdp_loader


@pytest.mark.parametrize("checkpoint_buffer", [False, True])
def test_presharded_native_values_and_aliases(hsdp_loader, monkeypatch, tmp_path, checkpoint_buffer):
    """DCP writes local shards directly while constructor buffers retain values and ties."""
    loader, values = hsdp_loader
    loader.ctx.od_config.hsdp_weight_load_strategy = "pre_sharded"
    if checkpoint_buffer:
        values["rope"] = torch.tensor([19.0, 23.0])
        save_file(values, tmp_path / "model.safetensors")
    save_file({k: v + 1 for k, v in values.items()}, tmp_path / "other.safetensors")

    def forbidden(*args, **kwargs):
        """The pre-sharded path must not invoke legacy writers or post-hooks."""
        pytest.fail("pre-sharded loading called a forbidden legacy operation")

    monkeypatch.setattr(fixtures.DiT, "load_weights", forbidden)
    monkeypatch.setattr(nn.Module, "to_empty", forbidden)
    monkeypatch.setattr(DiffusersPipelineLoader, "_finalize_pre_sharded_hsdp_loaded_weights", forbidden)
    monkeypatch.setattr(DiffusersPipelineLoader, "_process_pre_sharded_hsdp_groups_on_meta", forbidden)
    model, catalog = loader.build_structure()
    rope, scratch = model.transformer.rope, model.transformer.scratch
    preflight = loader.preflight(catalog, None)
    monkeypatch.setattr(preflight.reader_state, "_read", forbidden)
    storage = fixtures.NoHostStorage()
    loader.write(model, storage, SimpleNamespace(target=lambda name: None))
    assert isinstance(model.transformer.block.weight, DTensor)
    local = model.transformer.block.weight.to_local()
    assert torch.equal(local, values["block.weight"])
    assert torch.equal(model.transformer.root_weight.to_local(), values["root_weight"])
    assert model.transformer.rope is rope is model.transformer.rope_alias
    assert model.transformer.scratch is scratch and torch.equal(scratch, torch.tensor([11.0]))
    assert torch.equal(rope, values.get("rope", torch.tensor([3.0, 7.0])))
    final = loader.finalize(model, storage)
    assert all(entry.residency == "hsdp" for entry in final.entries)
    assert final.live("transformer.block.alias")[0] is model.transformer.block.weight
    torch.testing.assert_close(model.transformer.block(torch.eye(4)), values["block.weight"].T)


@pytest.mark.parametrize("failure", ["missing", "duplicate"])
def test_presharded_requires_each_actual_dcp_slice_once(hsdp_loader, monkeypatch, failure):
    """Returned names and repeated DCP execution cannot substitute for exact write coverage."""
    import torch.distributed.checkpoint as checkpoint

    loader, _ = hsdp_loader
    loader.ctx.od_config.hsdp_weight_load_strategy = "pre_sharded"
    model, catalog = loader.build_structure()
    loader.preflight(catalog, None)
    original = checkpoint.load

    def load(*args, **kwargs):
        """Omit all writes or repeat an otherwise real DCP read."""
        if failure == "duplicate":
            original(*args, **kwargs)
            original(*args, **kwargs)

    monkeypatch.setattr(checkpoint, "load", load)
    with pytest.raises(WriteError):
        loader.write(model, fixtures.NoHostStorage(), SimpleNamespace(target=lambda name: None))
    assert model.transformer.block.weight.is_meta


def test_presharded_checks_reader_file_immutability_before_allocating(hsdp_loader, tmp_path):
    """DCP cannot bypass the Reader's source identity and timestamp guard."""
    loader, values = hsdp_loader
    loader.ctx.od_config.hsdp_weight_load_strategy = "pre_sharded"
    model, catalog = loader.build_structure()
    loader.preflight(catalog, None)
    save_file({name: value + 1 for name, value in values.items()}, tmp_path / "model.safetensors")
    with pytest.raises(WriteError, match="changed"):
        loader.write(model, fixtures.NoHostStorage(), SimpleNamespace(target=lambda name: None))
    assert model.transformer.block.weight.is_meta


@pytest.mark.parametrize("field,value", [("lora_path", "adapter"), ("quantization_config", object())])
def test_presharded_rejects_lora_and_quantization_before_reading(hsdp_loader, field, value):
    """The generic Loader preserves the P28 restriction for direct internal callers."""
    loader, _ = hsdp_loader
    loader.ctx.od_config.hsdp_weight_load_strategy = "pre_sharded"
    setattr(loader.ctx.od_config, field, value)
    with pytest.raises(ConstructionError, match="pre_sharded"):
        loader.build_structure()
