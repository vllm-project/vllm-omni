# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resident Offloader runtime import-graph boundaries."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[4]
FORBIDDEN = (
    "vllm_omni.diffusion.weight_management.loader",
    "vllm_omni.diffusion.weight_management.host",
    "vllm_omni.diffusion.offloader",
    "vllm_omni.diffusion.cache",
    "vllm_omni.diffusion.model_loader",
    "vllm.model_executor.model_loader",
    "vllm_omni.host_weight_runtime",
    "safetensors",
)


def test_real_resident_import_graph_and_worktree_provenance():
    code = """
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from vllm_omni.diffusion.weight_management.components import ComponentCatalog, CatalogEntry, ComponentDecl, TensorDecl, _CATALOGS
from vllm_omni.diffusion.weight_management.interfaces import ParallelCoordinate, RankCoordinates, Topology
from tests.diffusion.weight_management.fakes import make_startup_context
baseline = set(sys.modules)
from vllm_omni.diffusion.weight_management.offload import create_offloader
from vllm_omni.diffusion.weight_management.offload import transaction, runtime
root = Path(sys.argv[1])
for module in (transaction, runtime):
    assert Path(module.__file__).is_relative_to(root), module.__file__
platform = SimpleNamespace(empty_cache=lambda: None, get_free_memory=lambda device: 1000)
transaction.current_omni_platform = platform
runtime.current_omni_platform = platform
model = nn.Linear(2, 2, bias=False)
decl = TensorDecl("weight", (), "", "parameter", (2, 2), torch.float32, (2, 1), True, None)
entry = CatalogEntry(ComponentDecl("dit", "dit", ""), ("",), (), (decl,), (), False, True, (), None)
catalog = ComponentCatalog({"dit": entry}, ("dit",), module_owners={"": "dit"})
_CATALOGS[model] = catalog
one = ParallelCoordinate(1, 0)
coordinate = RankCoordinates(one, one, one, one, one, one, one, None, None)
topology = Topology("0"*32, False, 0, 1, (), (coordinate,))
offloader = create_offloader(make_startup_context())
plan = offloader.plan(catalog, topology, None)
plan.bind_groups({})
closed = []
storage = SimpleNamespace(close=lambda: closed.append(True))
tx = offloader.prepare_materialization(model, plan, storage)
final_entry = SimpleNamespace(name="weight", component="dit", aliases=(), shape=(2, 2), dtype=torch.float32,
                             stride=(2, 1), residency="device", storage_key=None)
manifest = SimpleNamespace(entries=(final_entry,), live=lambda name: (model.weight,))
service = tx.commit(manifest)
with service.execution(), service.grad_mode():
    model(torch.ones(1, 2))
service.before_sleep()
service.after_wake()
service.close()
tx.abort()
assert closed == [True]
forbidden = tuple(sys.argv[2:])
loaded = sorted(name for name in set(sys.modules)-baseline
                if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden))
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(ROOT), *FORBIDDEN], capture_output=True, text=True, timeout=180
    )
    assert result.returncode == 0, result.stdout + result.stderr
