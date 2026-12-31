# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Public quantized startup releases late outputs while the model stays alive."""

import gc
import os
import secrets
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.loader.test_quant import TinyMethod
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import CommitError
from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl
from vllm_omni.diffusion.weight_management.host.record import LocalKey, LocalRecord
from vllm_omni.diffusion.weight_management.interfaces import Elections, RankFingerprints
from vllm_omni.diffusion.weight_management.offload import transaction
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
pytest_plugins = ("tests.diffusion.weight_management.loader.test_quant",)


class SpecialParameter(nn.Parameter):
    """A parameter whose subclass must survive binding and cleanup."""


class ReferenceLinear(nn.Linear):
    """Execute the registered CPU reference method's transposed weight and scale."""

    def forward(self, inputs):
        """Use the final quantized objects populated through module offloading."""
        return (inputs @ self.weight.float()) * self.weight_scale


class QuantOffloadPipeline(nn.Module):
    """Two yielding components with tied preweights and persistent buffers."""

    def __init__(self, root):
        """Use the registered reference transform and real safetensors sources."""
        super().__init__()
        self.part = ReferenceLinear(3, 2, bias=False)
        self.part.weight = SpecialParameter(self.part.weight, requires_grad=False)
        self.part.alias = self.part.weight
        self.part.quant_method = TinyMethod()
        self.dit = nn.Linear(3, 2, bias=False)
        self.dit.weight = SpecialParameter(self.dit.weight)
        self.dit.register_buffer("layout", torch.ones(2))
        self.dit.register_buffer("layout_alias", self.dit.layout)
        declare_components(self, (ComponentDecl("encoder", "text_encoder", "part"), ComponentDecl("dit", "dit", "dit")))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))
        declare_weights(self.dit, sources=WeightSource(str(root), files=("dit.safetensors",)))


@pytest.mark.parametrize("shared", [False, True], ids=["private", "shared"])
@pytest.mark.parametrize("phase", ["before_write", "abort", "invalid_manifest", "hook_failure", "close"])
def test_late_quant_output_cleanup(quant_loader, monkeypatch, tmp_path, shared, phase):
    """Abort and runtime close detach every host slot before releasing mappings."""
    save_file({"weight": torch.ones(2, 3), "layout": torch.ones(2)}, tmp_path / "dit.safetensors")
    monkeypatch.setattr(quant_loader, "_construct", lambda: QuantOffloadPipeline(tmp_path))
    monkeypatch.setattr(transaction.current_omni_platform, "get_free_memory", lambda device: 1_000_000)
    ctx = quant_loader.ctx
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    if phase == "hook_failure":
        from unittest.mock import Mock

        monkeypatch.setattr(transaction, "install_guard", Mock(side_effect=RuntimeError("hook failure")))
    offloader = UnifiedOffloader(ctx)
    model, catalog = quant_loader.build_structure()
    original = model.part.weight
    plan = offloader.plan(catalog, topology(), parse_policy_choice("module", None, host=HostPolicy(False, 0)))
    plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
    plan.bind_groups({})
    preflight = quant_loader.preflight(catalog, plan)
    if phase == "before_write":
        monkeypatch.setattr(
            preflight.reader_state, "_read", lambda *args: pytest.fail("abort before write read checkpoint payload")
        )
    manager = HostWeightManagerImpl(ctx)
    layout = manager.layout(plan, preflight.expected_manifest)
    layout.bind_groups({})
    record = LocalRecord(
        0, os.getpid(), "host", "boot", LocalKey("boot", (1, 2), (3, 4), (5, 6), os.geteuid()), (), 2**40, "test"
    )
    monkeypatch.setattr(manager, "local_record", lambda: record)
    topo = replace(topology(), deployment_id=secrets.token_hex(16), deployment_scoped=shared, records=(record,))
    names = tuple(sorted(tensor.name for file in layout.local_files for tensor in file.tensors))
    fingerprints = (
        RankFingerprints(
            0,
            preflight.content_identities,
            layout.plan_fingerprint,
            {},
            preflight.expected_manifest.write_groups,
            names,
        ),
    )
    sharing = manager.share_plan(topo, fingerprints)
    election = manager.elect(sharing)
    elections = Elections(election, (election.record(),))
    manager.admit(topo, sharing, elections, layout)
    storage = manager.allocate(layout, sharing, elections)
    election.close()
    tx = offloader.prepare_materialization(model, plan, storage)
    runtime = None
    inodes = set()
    try:
        assert not hasattr(model.part, "weight_scale")
        storage.connect_writer()
        addresses = {storage.view(name).data_ptr() for name in names}
        if shared:
            for line in Path("/proc/self/maps").read_text().splitlines():
                fields = line.split()
                start, end = (int(value, 16) for value in fields[0].split("-"))
                if any(start <= address < end for address in addresses):
                    inodes.add(int(fields[4]))
            assert inodes and 0 not in inodes
        if phase != "before_write":
            quant_loader.write(model, storage, tx)
            final = quant_loader.finalize(model, storage)
            quant_loader.close()
            assert model.part.weight is model.part.alias is original
            assert model.dit.layout is model.dit.layout_alias
            assert model.part.weight_scale.tolist() == [2.0]
            scale = model.part.weight_scale
            ranges = [interval for unit in plan.units.values() for interval in storage.ranges(unit)]
            addresses.update(interval.mapping.address for interval in ranges)
            if shared:
                assert ranges and all(interval.read_only for interval in ranges)
            del ranges
            if phase == "invalid_manifest":
                with pytest.raises(CommitError, match="manifest names differ"):
                    tx.commit(replace(final, entries=()))
            elif phase == "hook_failure":
                with pytest.raises(CommitError, match="resident commit failed"):
                    tx.commit(final)
            elif phase == "close":
                runtime = tx.commit(final)
                with runtime.execution(), runtime.grad_mode():
                    assert torch.equal(model.part(torch.ones(1, 3)), torch.tensor([[12.0, 30.0]]))
                    assert model.part.weight.stride() == (1, 3)
                    assert model.part.weight_scale.tolist() == [2.0]
                    assert torch.equal(model.dit(torch.ones(1, 3)), torch.tensor([[3.0, 3.0]]))
                    assert model.part.weight.numel() == model.part.weight_scale.numel() == 0
                runtime.close()
                runtime.close()
            del final
        tx.abort()
        tx.abort()
        quant_loader.close()
        assert model.part.weight is model.part.alias is original
        assert isinstance(original, SpecialParameter) and not original.requires_grad
        assert isinstance(model.dit.weight, SpecialParameter) and model.dit.weight.requires_grad
        assert model.dit.layout is model.dit.layout_alias
        if phase != "before_write":
            assert model.part.weight_scale is scale
            assert scale.numel() == 0
        assert all(tensor.is_meta or tensor.numel() == 0 for tensor in (*model.parameters(), *model.buffers()))
        gc.collect()
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split()
            start, end = (int(value, 16) for value in fields[0].split("-"))
            assert not any(start <= address < end for address in addresses)
            assert int(fields[4]) not in inodes
        if inodes:
            for fd in Path("/proc/self/fd").iterdir():
                try:
                    assert fd.stat().st_ino not in inodes
                except FileNotFoundError:
                    pass
    finally:
        if runtime is not None:
            runtime.close()
        tx.abort()
        storage.close()
        election.close()
