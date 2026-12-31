# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Direct-layout dispatch preserves class authority without importing unrelated models."""

import importlib
import subprocess
import sys

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.model_loader.checkpoint_adapters.direct_mmap import get_direct_mmap_adapter

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_generic_pipeline_dispatch_is_cold_and_does_not_import_model_or_serving_packages():
    """A real cold subprocess needs no Cosmos3/audio dependency for a plain DiT."""
    code = """
import sys
from torch import nn
from vllm_omni.diffusion.model_loader.checkpoint_adapters.direct_mmap import get_direct_mmap_adapter
prefixes = (
    'vllm_omni.diffusion.models.magi2',
    'vllm_omni.diffusion.models.minimax_h3',
    'vllm_omni.diffusion.models.cosmos3',
    'vllm_omni.entrypoints.openai',
)
assert not [name for name in sys.modules if any(name == p or name.startswith(p + '.') for p in prefixes)]
assert get_direct_mmap_adapter(nn.Sequential(nn.Linear(2, 2, device='meta'))) is None
assert not [name for name in sys.modules if any(name == p or name.startswith(p + '.') for p in prefixes)]
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize(
    "module_name,class_name,custom",
    [
        ("vllm_omni.diffusion.models.magi2.modeling_magi2", "Magi2PreviewTransformer", False),
        ("vllm_omni.diffusion.models.magi2.modeling", "Magi2Transformer", False),
        ("vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer", "MiniMaxH3DiTModel", True),
        ("vllm_omni.diffusion.models.minimax_h3.encoder", "MiniMaxH3Qwen3VLEncoder", True),
        ("vllm_omni.diffusion.models.cosmos3.transformer_cosmos3", "Cosmos3VFMTransformer", True),
    ],
)
def test_actual_adapter_classes_and_subclasses_keep_their_tensor_policy(module_name, class_name, custom, subclass):
    """Actual registered class identities select their unchanged policies without constructing weights."""
    model_class = vars(importlib.import_module(module_name))[class_name]
    if subclass:
        model_class = type("InheritedAdapterModel", (model_class,), {})
    model = model_class.__new__(model_class)
    nn.Module.__init__(model)
    pipeline = nn.Sequential(model)
    target = nn.Parameter(torch.empty(2, 3, device="meta"))
    target.mmap_weight_transform = torch.neg
    adapter = get_direct_mmap_adapter(pipeline)
    assert adapter is not None
    policy = adapter.policy_for("owner.weight", target)
    assert policy is not None and policy.allow_custom_loader is custom
    if custom:
        assert policy.transform is None
    else:
        assert policy.transform is torch.neg


def test_class_name_and_module_name_do_not_grant_adapter_authority():
    """An unrelated class with a matching qualified name is not the loaded model class."""
    pretender = type(
        "MiniMaxH3DiTModel",
        (nn.Module,),
        {"__module__": "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer"},
    )
    assert get_direct_mmap_adapter(pretender()) is None
