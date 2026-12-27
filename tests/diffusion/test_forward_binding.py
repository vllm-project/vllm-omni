# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.worker.forward_binding import TransformerForwardBinding

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

TARGET = "transformer.forward"
A, B, C = "a" * 64, "b" * 64, "c" * 64


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.calls = []

    def forward(self, x):
        self.calls.append("A")
        return x * self.weight + 1


def _candidate(self, x):
    self.calls.append("B")
    return x * self.weight + 10


def _fail(self, x):
    self.calls.append("C")
    raise RuntimeError("trial failed")


@pytest.fixture
def target():
    pipeline = nn.Module()
    pipeline.transformer = _Transformer()
    runner = SimpleNamespace(pipeline=pipeline)
    binding = TransformerForwardBinding(runner, {A: _Transformer.forward, B: _candidate, C: _fail})
    return runner, pipeline.transformer, binding


def test_forward_plan_restores_previous_then_startup(target):
    runner, module, binding = target
    weight, address = module.weight, module.weight.data_ptr()
    signature = inspect.signature(module.forward)
    module.register_forward_pre_hook(lambda mod, args: mod.calls.append("before"))
    module.register_forward_hook(lambda mod, args, out: mod.calls.append("after"))
    peer = _Transformer()

    def call(value):
        return runner.pipeline.transformer(torch.tensor(value)).item()

    assert call(3) == 7
    assert not binding.apply(binding.preflight(TARGET, A, expected_revision=0))
    assert binding.revision == 0 and "forward" not in vars(module)
    for cycle in range(10):
        revision = cycle * 4
        module.calls.clear()
        install = binding.preflight(TARGET, B, expected_revision=revision)
        assert not module.calls and "forward" not in vars(module)
        assert binding.apply(install)
        assert inspect.signature(module.forward) == signature
        previous = module.forward
        assert call(3) == 16 and call(5) == 20
        assert peer(torch.tensor(3)).item() == 7
        assert not binding.apply(binding.preflight(TARGET, B, expected_revision=revision + 1))
        failed = binding.preflight(TARGET, C, expected_revision=revision + 1)
        assert binding.apply(failed)
        with pytest.raises(RuntimeError, match="trial failed"):
            call(3)
        binding.undo(failed)
        assert module.forward is previous and call(3) == 16
        binding.restore(expected_revision=revision + 3)
        assert "forward" not in vars(module) and call(3) == 7
        assert binding.revision == revision + 4
        assert module.calls == ["before", "B", "after"] * 2 + [
            "before",
            "C",
            "before",
            "B",
            "after",
            "before",
            "A",
            "after",
        ]
        assert module.weight is weight and module.weight.data_ptr() == address


@pytest.mark.parametrize("name,digest", [("missing", A), (TARGET, "0" * 64), (TARGET, "bad")])
def test_forward_plan_preflight_is_read_only(target, name, digest):
    _, module, binding = target
    with pytest.raises(ValueError):
        binding.preflight(name, digest, expected_revision=0)
    assert not module.calls and "forward" not in vars(module) and binding.revision == 0


def test_forward_plan_rejects_foreign_and_stale_plans(target):
    runner, module, binding = target
    other = TransformerForwardBinding(runner, {B: _candidate})
    plan = binding.preflight(TARGET, B, expected_revision=0)
    with pytest.raises(RuntimeError, match="Foreign"):
        other.apply(plan)
    binding.apply(plan)
    binding.undo(plan)
    with pytest.raises(RuntimeError, match="stale"):
        binding.apply(plan)
    with pytest.raises(RuntimeError, match="Stale"):
        binding.preflight(TARGET, B, expected_revision=0)
    with pytest.raises(RuntimeError, match="active"):
        binding.undo(plan)
    assert "forward" not in vars(module) and binding.revision == 2


@pytest.mark.parametrize("stage", ["apply", "undo", "restore"])
@pytest.mark.parametrize(
    "change", ["owner", "pipeline", "alias", "graph", "slot", "hooks", "compiled", "missing", "bypass"]
)
def test_forward_plan_rechecks_dispatch_before_every_write(target, stage, change):
    runner, module, binding = target
    plan = binding.preflight(TARGET, B, expected_revision=0)
    if stage != "apply":
        binding.apply(plan)
    pipeline = runner.pipeline
    if change == "owner":
        pipeline.transformer = _Transformer()
    elif change == "pipeline":
        runner.pipeline = nn.Module()
        runner.pipeline.transformer = module
    elif change == "alias":
        pipeline.other = module
    elif change == "graph":
        pipeline._denoise_graph_runner = object()
    elif change == "slot":
        module.forward = _fail.__get__(module)
    elif change == "hooks":
        module._hook_registry = object()
    elif change == "compiled":
        module._compiled_call_impl = object()
    elif change == "bypass":
        module._call_impl = lambda x: x
    elif change == "missing":
        del pipeline.transformer
    before = vars(module).get("forward")
    revision = binding.revision
    with pytest.raises((RuntimeError, ValueError)):
        if stage == "apply":
            binding.apply(plan)
        elif stage == "undo":
            binding.undo(plan)
        else:
            binding.restore(expected_revision=revision)
    assert vars(module).get("forward") is before and binding.revision == revision
    assert not module.calls


def test_forward_plan_rejects_changed_candidate_and_undo_slot(target, monkeypatch):
    _, module, binding = target
    plan = binding.preflight(TARGET, B, expected_revision=0)
    with monkeypatch.context() as patch:
        patch.setattr(_candidate, "__code__", _fail.__code__)
        with pytest.raises(ValueError, match="Changed"):
            binding.apply(plan)
    assert "forward" not in vars(module)
    binding.apply(plan)
    failed = binding.preflight(TARGET, C, expected_revision=1)
    binding.apply(failed)
    monkeypatch.setattr(_candidate, "__code__", _fail.__code__)
    with pytest.raises(RuntimeError, match="Saved"):
        binding.undo(failed)
    assert module.forward.__func__ is _fail and binding.revision == 2


@pytest.mark.parametrize("digest", ["", "a" * 63, "z" * 64, "1" * 65])
def test_forward_plan_requires_canonical_digest(target, digest):
    runner, module, _ = target
    with pytest.raises(ValueError, match="digest"):
        TransformerForwardBinding(runner, {digest: _candidate})
    assert not module.calls and "forward" not in vars(module)


def test_forward_plan_rejects_signature_mismatch(target):
    runner, module, _ = target

    def renamed(self, input_tensor):
        raise AssertionError("should not run")

    binding = TransformerForwardBinding(runner, {B: renamed})
    with pytest.raises(ValueError, match="signature"):
        binding.preflight(TARGET, B, expected_revision=0)
    assert "forward" not in vars(module) and not module.calls
