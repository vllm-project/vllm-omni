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
    is_request_owned_source,
    mark_request_owned_source,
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
    source = _AcceleratorTensor()
    mark_request_owned_source(source)
    assert comparison_snapshot(source, version=None, immutable_accelerator_source=True) is None


def test_unmarked_accelerator_sources_are_still_snapshotted():
    with torch.inference_mode():
        source = torch.ones(2, device="meta")
    snapshot = comparison_snapshot(source, version=None, immutable_accelerator_source=True)
    assert snapshot is not None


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
        source = mark_request_owned_source(torch.ones(1, 4, 8, device="meta"))
    assert is_request_owned_source(source)
    with HeliosConditioningCache(immutable_accelerator_sources=True) as cache:
        first, first_layers = cache.prepare(source, branch="positive", projection_revision=("r", 1), build=_meta_build)
        hit, hit_layers = cache.prepare(source, branch="positive", projection_revision=("r", 1), build=_meta_build)
        assert hit is first
        assert hit_layers is not None

        # A replaced source object (the producer contract on prompt change)
        # must trigger a rebuild even with an identical value.
        with torch.inference_mode():
            replacement = mark_request_owned_source(torch.ones(1, 4, 8, device="meta"))
        rebuilt, _ = cache.prepare(replacement, branch="positive", projection_revision=("r", 1), build=_meta_build)
        assert rebuilt is not first

        # A changed projection revision must also rebuild.
        bumped, _ = cache.prepare(source, branch="positive", projection_revision=("r", 2), build=_meta_build)
        assert bumped is not first
    assert equal_calls == []


def _fake_pipeline_state():
    from types import SimpleNamespace

    sampling = SimpleNamespace(
        extra_args={},
        height=64,
        width=64,
        num_frames=4,
        num_inference_steps=1,
        guidance_scale_provided=False,
        guidance_scale=5.0,
        generator=None,
        seed=0,
        num_outputs_per_prompt=1,
        max_sequence_length=8,
    )
    return SimpleNamespace(
        request_id="req-test",
        prompt="a test prompt",
        sampling=sampling,
        extra={},
        prompt_embeds=None,
        negative_prompt_embeds=None,
        do_true_cfg=False,
        chunk_index=0,
        step_in_chunk=0,
        total_chunks=1,
    )


def _fake_pipeline(prompt_embeds):
    from types import SimpleNamespace

    pipeline = SimpleNamespace(
        device=torch.device("cpu"),
        do_classifier_free_guidance=True,
        vae=SimpleNamespace(
            device=torch.device("cpu"),
            dtype=torch.float32,
            config=SimpleNamespace(latents_mean=[0.0, 0.0], latents_std=[1.0, 1.0], z_dim=2),
        ),
        transformer=SimpleNamespace(dtype=torch.float32, config=SimpleNamespace(in_channels=16)),
        vae_scale_factor_temporal=4,
        vae_scale_factor_spatial=8,
        encode_prompt=lambda **kwargs: (prompt_embeds, None),
    )
    return pipeline


def test_prompt_to_cache_path_marks_producer_source_and_rebuilds_on_replacement(monkeypatch):
    """Exercise the real pipeline producer -> transformer cache path."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.helios.helios_transformer import HeliosTransformer3DModel
    from vllm_omni.diffusion.models.helios.pipeline_helios import HeliosPipeline

    equal_calls = _spy_torch_equal(monkeypatch)
    with torch.inference_mode():
        prompt_embeds = torch.ones(1, 4, 8, device="meta")
    pipeline = _fake_pipeline(prompt_embeds)
    state = _fake_pipeline_state()
    HeliosPipeline.prepare_encode(pipeline, state)

    assert is_request_owned_source(state.prompt_embeds)

    transformer = SimpleNamespace(
        _cache_enabled=lambda: True,
        _conditioning_projection_revision=lambda: ("owner", 1),
        condition_embedder=SimpleNamespace(text_embedder=lambda value: value * 2),
        blocks=[
            SimpleNamespace(
                attn2=SimpleNamespace(project_kv=lambda value: (value.unsqueeze(2), value.unsqueeze(2)))
            )
        ],
    )
    with HeliosConditioningCache(immutable_accelerator_sources=True) as cache:
        first, _ = HeliosTransformer3DModel._prepare_conditioning(
            transformer, state.prompt_embeds, cache, "positive"
        )
        hit, _ = HeliosTransformer3DModel._prepare_conditioning(
            transformer, state.prompt_embeds, cache, "positive"
        )
        assert hit is first

        with torch.inference_mode():
            replacement = torch.ones(1, 4, 8, device="meta")
        mark_request_owned_source(replacement)
        rebuilt, _ = HeliosTransformer3DModel._prepare_conditioning(transformer, replacement, cache, "positive")
        assert rebuilt is not first
    assert equal_calls == []
