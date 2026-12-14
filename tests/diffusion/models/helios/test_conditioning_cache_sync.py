# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for the conditioning-cache comparison path.

Inference tensors (the default serving path) carry no version counter, so the
cache used to fall back to a full ``torch.equal`` against an owned snapshot on
every denoise step. On an accelerator that comparison returns a host bool and
therefore synchronises the device inside the denoise loop.
"""

import pytest
import torch

from vllm_omni.diffusion.models.helios.conditioning_cache import (
    HeliosConditioningCache,
    comparison_snapshot,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _AcceleratorTensor:
    """Stand-in for an NPU-resident source."""

    device = type("_Device", (), {"type": "npu"})()

    def detach(self):  # pragma: no cover - must never be reached
        raise AssertionError("accelerator sources must not be snapshotted")


def test_versioned_sources_need_no_snapshot():
    assert comparison_snapshot(torch.zeros(2), version=7) is None


def test_accelerator_sources_are_not_copied():
    assert comparison_snapshot(_AcceleratorTensor(), version=None, immutable_accelerator_source=True) is None


def test_host_inference_tensor_is_still_snapshotted():
    with torch.inference_mode():
        source = torch.arange(4.0)
        snapshot = comparison_snapshot(source, version=None)
    assert snapshot is not None
    assert torch.equal(snapshot, source)
    assert snapshot.data_ptr() != source.data_ptr()


def _build(value):
    projected = value * 2
    key_value = value.new_zeros(1, value.shape[1], 2, 4)
    return projected, [(key_value, key_value)]


def test_cache_hit_and_host_mutation_detection():
    with torch.inference_mode():
        with HeliosConditioningCache() as cache:
            source = torch.ones(1, 4, 8)
            first, _ = cache.prepare(source, branch="positive", projection_revision=("r", 1), build=_build)
            hit, _ = cache.prepare(source, branch="positive", projection_revision=("r", 1), build=_build)
            assert hit is first

            source.add_(1.0)
            rebuilt, _ = cache.prepare(source, branch="positive", projection_revision=("r", 1), build=_build)
    assert rebuilt is not first
    assert torch.equal(rebuilt, torch.full((1, 4, 8), 4.0))


def _meta_build(value):
    """Project a meta source the way the transformer would build meta K/V."""
    projected = value * 2
    key_value = torch.zeros(1, value.shape[1], 2, 4, device="meta")
    return projected, [(key_value, key_value)]


def _spy_torch_equal(monkeypatch):
    """Fail the test if any value comparison runs on the accelerator hit path."""
    calls = []
    real_equal = torch.equal

    def spy(a, b):
        calls.append((tuple(a.shape) if hasattr(a, "shape") else None,))
        return real_equal(a, b)

    monkeypatch.setattr("vllm_omni.diffusion.models.helios.conditioning_cache.torch.equal", spy)
    return calls


def test_opted_in_cache_hits_accelerator_source_without_value_comparison(monkeypatch):
    """The opted-in accelerator hit reuses on identity/metadata/revision alone.

    A meta source is versionless (inference mode) and non-CPU, so it models the
    accelerator serving path: comparison_snapshot returns None and the hit must
    be decided without any value comparison (torch.equal synchronises on a real
    device, so the spy must record zero calls).
    """
    equal_calls = _spy_torch_equal(monkeypatch)
    with torch.inference_mode():
        source = torch.ones(1, 4, 8, device="meta")
    with HeliosConditioningCache(immutable_accelerator_sources=True) as cache:
        first, first_layers = cache.prepare(source, branch="positive", projection_revision=("r", 1), build=_meta_build)
        hit, hit_layers = cache.prepare(source, branch="positive", projection_revision=("r", 1), build=_meta_build)
        assert hit is first
        assert hit_layers is not None

        # A replaced source object (the producer contract on prompt change)
        # must trigger a rebuild even with an identical value.
        with torch.inference_mode():
            replacement = torch.ones(1, 4, 8, device="meta")
        rebuilt, _ = cache.prepare(replacement, branch="positive", projection_revision=("r", 1), build=_meta_build)
        assert rebuilt is not first

        # A changed projection revision must also rebuild.
        bumped, _ = cache.prepare(source, branch="positive", projection_revision=("r", 2), build=_meta_build)
        assert bumped is not first
    assert equal_calls == []
