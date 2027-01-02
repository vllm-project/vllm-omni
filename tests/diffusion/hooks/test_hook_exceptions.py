# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exceptional hook exits preserve model errors and cache-forward composition."""

import pytest
from torch import nn

from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("phase", ["pre", "forward", "post", "override"])
def test_only_pending_successful_pre_hooks_receive_exception_exit(phase):
    """Callbacks unwind successful entries whose post-forward has not started."""
    events = []
    failure = ValueError("original failure")

    class Module(nn.Module):
        """Small original forward with an injectable failure."""

        def forward(self, value):
            events.append("forward")
            if phase == "forward":
                raise failure
            return value

    class Hook(ModelHook):
        """Record entry, normal completion and exceptional completion."""

        def __init__(self, name):
            self.name = name

        def pre_forward(self, module, *args, **kwargs):
            events.append(f"pre:{self.name}")
            if phase == "pre" and self.name == "b":
                raise failure
            return args, kwargs

        def post_forward(self, module, output):
            events.append(f"post:{self.name}")
            if phase == "post" and self.name == "b":
                raise failure
            return output

        def on_forward_error(self, module, error):
            assert error is failure
            events.append(f"error:{self.name}")

    class Override(Hook):
        """Represent an existing cache replacement of the original forward."""

        def new_forward(self, module, *args, **kwargs):
            raise failure

    module = Module()
    registry = HookRegistry.get_or_create(module)
    registry.register_hook("a", Hook("a"))
    registry.register_hook("b", Hook("b"))
    if phase == "override":
        registry.register_hook("cache", Override("cache"))
    with pytest.raises(ValueError) as caught:
        module("input")
    assert caught.value is failure
    expected = {
        "pre": ["pre:a", "pre:b", "error:a"],
        "forward": ["pre:a", "pre:b", "forward", "error:b", "error:a"],
        "post": ["pre:a", "pre:b", "forward", "post:b", "error:a"],
        "override": ["pre:a", "pre:b", "pre:cache", "error:cache", "error:b", "error:a"],
    }
    assert events == expected[phase]


def test_error_callback_failure_does_not_replace_original_or_skip_other_exits(caplog):
    """Ordinary cleanup failures are logged while every remaining exit runs."""
    original = ValueError("model failed")
    events = []

    class Module(nn.Module):
        """Raise the exact original error object."""

        def forward(self):
            raise original

    class Hook(ModelHook):
        """Inject an error from one exceptional callback."""

        def __init__(self, name):
            self.name = name

        def on_forward_error(self, module, error):
            events.append(self.name)
            if self.name == "b":
                raise RuntimeError("cleanup failed")

    module = Module()
    registry = HookRegistry.get_or_create(module)
    registry.register_hook("a", Hook("a"))
    registry.register_hook("b", Hook("b"))
    with pytest.raises(ValueError) as caught:
        module()
    assert caught.value is original and events == ["b", "a"]
    assert "cleanup failed" in caplog.text


def test_original_cancellation_is_preserved_after_exception_exit():
    """Control-flow exceptions also unwind successful hook entry state."""
    failure = KeyboardInterrupt()
    calls = []

    class Module(nn.Module):
        """Simulate cancellation inside the original forward."""

        def forward(self):
            raise failure

    class Hook(ModelHook):
        """Observe the same cancellation object during exceptional cleanup."""

        def on_forward_error(self, module, error):
            calls.append(error)

    module = Module()
    HookRegistry.get_or_create(module).register_hook("managed", Hook())
    with pytest.raises(KeyboardInterrupt) as caught:
        module()
    assert caught.value is failure and calls == [failure]


def test_cleanup_cancellation_runs_remaining_exits_and_preserves_original_cause():
    """A cancellation takes precedence after all pending callbacks have run."""
    failure = ValueError("model failed")
    cancellation = KeyboardInterrupt()
    calls = []

    class Module(nn.Module):
        """Raise an ordinary error before cleanup is interrupted."""

        def forward(self):
            raise failure

    class Hook(ModelHook):
        """Cancel one exceptional callback without skipping its predecessor."""

        def __init__(self, name):
            self.name = name

        def on_forward_error(self, module, error):
            calls.append(self.name)
            if self.name == "b":
                raise cancellation

    module = Module()
    registry = HookRegistry.get_or_create(module)
    registry.register_hook("a", Hook("a"))
    registry.register_hook("b", Hook("b"))
    with pytest.raises(KeyboardInterrupt) as caught:
        module()
    assert caught.value is cancellation and caught.value.__cause__ is failure
    assert calls == ["b", "a"]
