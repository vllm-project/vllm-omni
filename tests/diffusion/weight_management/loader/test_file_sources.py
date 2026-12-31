# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check checkpoint file views and fallback writes against CPU reference values."""

from contextlib import closing
from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.weight_management.fakes import CPUOffloader
from tests.diffusion.weight_management.loader.test_reader import context_for
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, ShardGroupSpec, declare_components
from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.rules import Conversion, KeepFp32, RuleTable
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _declared_offloader(tmp_path, monkeypatch, construct):
    ctx = context_for(tmp_path)
    ctx.od_config.stage_id = 0
    document = {"components": {"transformer": {"mode": "module"}}}
    policy = parse_policy_choice(None, document, host=HostPolicy(False, 0))
    loader = UnifiedLoader(replace(ctx, policy=policy))
    monkeypatch.setattr(loader, "_construct", construct)
    return CPUOffloader(loader)


def test_declared_component_uses_winning_source_and_keeps_custom_loader(tmp_path, monkeypatch, unified):
    expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    save_file({"prefix.weight": -expected, "prefix.bias": torch.ones(2)}, tmp_path / "first.safetensors")
    save_file({"weight": expected}, tmp_path / "last.safetensors")

    def construct():
        model = nn.Module()
        model.part = nn.Linear(3, 2, device="meta")
        model.part.bias.weight_loader = lambda target, tensor: target.copy_(tensor * 2)
        declare_components(model, (ComponentDecl("transformer", "dit", "part"),))
        declare_weights(
            model.part,
            sources=(
                WeightSource(str(tmp_path), files=("first.safetensors",), strip_prefix="prefix."),
                WeightSource("last.safetensors"),
            ),
        )
        return model

    offloader = _declared_offloader(tmp_path, monkeypatch, construct)
    with closing(offloader.start()) as handle:
        actual = handle.model.part
        torch.testing.assert_close(actual.weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual.bias, torch.full((2,), 2.0))
        assert offloader.region("part.weight").mapping.kind == "checkpoint"
        assert offloader.region("part.bias").mapping.kind == "private"


@pytest.mark.parametrize("custom_writer", [False, True])
def test_standard_rules_preserve_renames_but_materialize_rounded_values(tmp_path, monkeypatch, unified, custom_writer):
    weight = torch.arange(4, dtype=torch.float32).reshape(2, 2) + 0.12345
    bias = torch.tensor([0.12345, 1.23456])
    save_file({"kernel": weight, "bias": bias}, tmp_path / "model.safetensors")
    rules = RuleTable(
        "torch.nn.Linear",
        1,
        {},
        conversions=(Conversion("rename", "weight", src="kernel"),),
        keep_fp32=(KeepFp32("weight", "checkpoint"), KeepFp32("bias", "stage_rounded")),
    )

    def writer(module, weights):
        for name, value in weights:
            getattr(module, name).copy_(value * 2)

    def construct():
        model = nn.Module()
        model.part = nn.Linear(2, 2, dtype=torch.bfloat16)
        declare_components(model, (ComponentDecl("transformer", "dit", "part"),))
        declare_weights(
            model.part, sources=WeightSource(str(tmp_path)), rules=rules, writer=writer if custom_writer else None
        )
        return model

    offloader = _declared_offloader(tmp_path, monkeypatch, construct)
    with closing(offloader.start()) as handle:
        actual = handle.model.part
        scale = 2 if custom_writer else 1
        torch.testing.assert_close(actual.weight, weight * scale, rtol=0, atol=0)
        torch.testing.assert_close(actual.bias, bias.bfloat16().float() * scale, rtol=0, atol=0)
        assert offloader.region("part.weight").mapping.kind == ("private" if custom_writer else "checkpoint")
        assert offloader.region("part.bias").mapping.kind == "private"


@pytest.mark.parametrize(
    "rows, dtype, error", [(3, torch.float32, "checkpoint rows"), (4, torch.float16, "expected .*torch.float32")]
)
def test_standard_shard_rejects_incompatible_checkpoint(tmp_path, monkeypatch, unified, rows, dtype, error):
    save_file({"weight": torch.ones(rows, 2, dtype=dtype)}, tmp_path / "model.safetensors")

    def construct():
        model = nn.Module()
        model.part = nn.Linear(2, 2, bias=False, dtype=torch.float32)
        declare_components(model, (ComponentDecl("transformer", "dit", "part"),))
        declare_weights(
            model.part,
            sources=WeightSource(str(tmp_path)),
            writer="standard",
            row_shards={"weight": ShardGroupSpec("rows", 2, 1)},
            strict_dtype=True,
        )
        return model

    with pytest.raises(PreflightError, match=error):
        _declared_offloader(tmp_path, monkeypatch, construct).start()
