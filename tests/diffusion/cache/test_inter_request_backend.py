# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the inter-request cache backend polymorphic hooks (CPU-only).

Exercises InterRequestCacheBackend.short_circuit_requests /
post_forward_store / merge_hit_outputs with fake requests and pipelines:
- exact hit short-circuits forward
- seedless / image-conditioned requests bypass the cache
- semantic-hit resume path (with a stubbed CLIP) sets resume_from_step
"""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.cache.inter_request.backend import InterRequestCacheBackend
from vllm_omni.diffusion.data import DiffusionCacheConfig, DiffusionOutput, OmniDiffusionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class FakePipeline:
    od_config: OmniDiffusionConfig
    diffusion_lora_fixed_adapter: bool = False

    def supports_cached_step_resume(self, req):
        return True

    def __init__(self):
        self._diffuse_step_hooks = []

    def register_diffuse_step_hook(self, hook):
        self._diffuse_step_hooks.append(hook)


def make_req(prompt="a cat", seed=42, **over):
    sp = dict(
        height=480,
        width=832,
        num_inference_steps=20,
        guidance_scale=4.0,
        guidance_scale_provided=True,
        true_cfg_scale=1.0,
        seed=seed,
        generator=None,
        sigmas=None,
        max_sequence_length=None,
        num_outputs_per_prompt=1,
        num_frames=1,
        resume_from_step=0,
        resume_latents=None,
    )
    sp.update(over)
    return SimpleNamespace(prompt=prompt, sampling_params=SimpleNamespace(**sp))


@pytest.fixture
def backend():
    cfg = DiffusionCacheConfig()  # no LMCache dir, no CLIP → exact hits only
    b = InterRequestCacheBackend(cfg)
    b.enable(FakePipeline())
    return b


def store_one(backend, req, tensor=None):
    out = DiffusionOutput(output=tensor if tensor is not None else torch.full((2, 2), 5.0))
    backend.post_forward_store([req], [out], target_device=None, runner=None)
    return out


class TestShortCircuit:
    @pytest.mark.parametrize("scales", [0.8, [0.8, 0.4]])
    def test_stacked_loras_bypass_exact_and_semantic_reuse(self, backend, monkeypatch, scales):
        from vllm_omni.lora.request import LoRARequest

        a, b, c = (LoRARequest(name, i, f"adapter-{name}") for i, name in enumerate("abc", 1))
        backend._clip_model = object()
        monkeypatch.setattr(backend, "encode_prompt", lambda prompt: torch.ones(2))
        single = make_req(lora_request=a, lora_scale=0.8)
        result = torch.ones(1)
        assert backend.store(single, result) is not None
        assert torch.equal(backend.lookup(single), result)
        assert backend.semantic_lookup(single)[3] == single.prompt

        for adapters in ([a, b], [a, c], [b, a]):
            req = make_req(lora_request=adapters, lora_scale=scales)
            assert backend.store(req, result) is None
            assert backend.lookup(req) is None
            assert backend.semantic_lookup(req)[0] is None
            assert backend.short_circuit_requests([req], target_device=None) == ([], [req])
        assert backend.cache_store.size == 1

    def test_exact_hit_skips_forward(self, backend):
        req = make_req()
        store_one(backend, req)

        hits, remaining = backend.short_circuit_requests([make_req()], target_device=None)
        assert len(hits) == 1
        assert remaining == []
        idx, hit_out = hits[0]
        assert idx == 0
        assert torch.equal(hit_out.output, torch.full((2, 2), 5.0))

    def test_miss_returns_request(self, backend):
        store_one(backend, make_req(prompt="first"))
        hits, remaining = backend.short_circuit_requests([make_req(prompt="different")], target_device=None)
        assert hits == []
        assert len(remaining) == 1

    def test_seedless_request_bypasses_cache(self, backend):
        req = make_req(seed=None)
        # store is a no-op for seedless (key build refuses)
        store_one(backend, req, torch.full((2, 2), 9.0))
        hits, remaining = backend.short_circuit_requests([make_req(seed=None)], target_device=None)
        assert hits == []
        assert len(remaining) == 1

    def test_image_conditioned_request_bypasses_cache(self, backend):
        req = make_req(prompt={"prompt": "edit", "multi_modal_data": {"image": "a.png"}})
        store_one(backend, req, torch.full((2, 2), 1.0))
        hits, remaining = backend.short_circuit_requests([req], target_device=None)
        assert hits == []
        assert len(remaining) == 1


class TestPostForwardStore:
    def test_slices_batched_recordings_by_request(self, backend):
        first = make_req(prompt="first")
        second = make_req(prompt="second", num_outputs_per_prompt=2)
        latents = torch.tensor([[1.0], [2.0], [3.0]])
        backend.before_diffuse()
        backend.recorder.record(0, 10.0, latents)
        outputs = [DiffusionOutput(output=latents[:1]), DiffusionOutput(output=latents[1:])]
        backend.post_forward_store([first, second], outputs, None, None)

        assert torch.equal(backend.lookup_step_latents(first)[0].latent, latents[:1])
        assert torch.equal(backend.lookup_step_latents(second)[0].latent, latents[1:])
        hits, remaining = backend.short_circuit_requests([first, second], target_device=None)
        assert [index for index, _ in hits] == [0, 1]
        assert not remaining

    def test_store_then_exact_hit(self, backend):
        store_one(backend, make_req())
        hits, remaining = backend.short_circuit_requests([make_req()], target_device=None)
        assert len(hits) == 1 and remaining == []

    def test_post_forward_noop_when_disabled(self, backend):
        backend.enabled = False
        out = DiffusionOutput(output=torch.zeros(1))
        result = backend.post_forward_store([make_req()], [out], None, None)
        assert result is not None  # outputs returned unchanged


class TestImageEmbedding:
    @pytest.fixture
    def clip_backend(self, backend, monkeypatch):
        backend._clip_model = backend._full_clip_model = object()
        monkeypatch.setattr(backend, "encode_prompt", lambda _: torch.tensor([1.0, 0.0]))
        try:
            yield backend
        finally:
            backend.shutdown()

    def test_rgb_uses_cached_cpu_copy_for_hybrid_match(self, clip_backend, monkeypatch):
        started, release = Event(), Event()
        encoded = []
        encode_image = clip_backend._encode_image_cpu
        clip_backend._clip_image_processor = Mock(return_value={})
        clip_backend._full_clip_model = Mock()
        clip_backend._full_clip_model.get_image_features.return_value = torch.tensor([[0.0, 1.0]])

        def encode(image):
            started.set()
            if release.wait(5):
                encoded.append(image)
                return encode_image(image)
            return None

        monkeypatch.setattr(clip_backend, "_encode_image_cpu", encode)
        pixels = torch.ones(1, 3, 4, 4)
        try:
            store_one(clip_backend, make_req(), pixels)
            assert started.wait(2)
            pixels.zero_()
        finally:
            release.set()
        clip_backend.shutdown()
        store = clip_backend.cache_store
        entry = next(iter(store._store.values()))
        assert len(encoded) == 1 and encoded[0] is entry.latents
        assert encoded[0].device.type == "cpu" and torch.all(encoded[0] == 1)
        image = clip_backend._clip_image_processor.call_args.kwargs["images"][0]
        assert image.getpixel((0, 0)) == (255, 255, 255)
        match = store.semantic_search(torch.tensor([1.0, 0.0]), threshold=0.1)
        assert match[-1] == "hybrid"
        assert match[2] == pytest.approx(torch.sigmoid(torch.tensor(-1.0)).item())

    def test_busy_encoders_leave_next_entry_text_only(self, clip_backend, monkeypatch):
        release = Event()

        def encode(image):
            release.wait(5)
            return torch.tensor([1.0, 0.0])

        monkeypatch.setattr(clip_backend, "_encode_image_cpu", encode)
        try:
            for seed in range(3):
                store_one(clip_backend, make_req(seed=seed), torch.ones(1, 3, 2, 2))
        finally:
            release.set()
        clip_backend.shutdown()
        entries = list(clip_backend.cache_store._store.values())
        assert [e.image_embedding is not None for e in entries] == [True, True, False]
        assert all(e.clip_embedding is not None for e in entries)

    @pytest.mark.parametrize(
        ("output_type", "shape", "penalty"),
        [
            ("latent", (1, 16, 2, 2), True),
            ("latent", (1, 3, 2, 2), True),
            ("pt", (1, 4, 2, 2), True),
            ("pt", (1, 3, 2, 2, 2), True),
            ("pt", (1, 3, 2, 2), False),
        ],
    )
    def test_skips_extra_decode_and_encoding(self, clip_backend, monkeypatch, output_type, shape, penalty):
        from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

        runner = object.__new__(DiffusionModelRunner)
        runner.cache_backend = clip_backend
        decode, encode = Mock(return_value=None), Mock(return_value=None)
        monkeypatch.setattr(clip_backend._pipeline, "_decode_latents", decode, raising=False)
        monkeypatch.setattr(clip_backend._pipeline, "vae", torch.nn.Linear(1, 1), raising=False)
        monkeypatch.setattr(clip_backend, "_encode_image_cpu", encode)
        clip_backend._use_t2i_penalty = penalty
        req = make_req(output_type=output_type)
        output = DiffusionOutput(output=torch.ones(shape))
        clip_backend.post_forward_store([req], [output], None, runner)
        clip_backend.shutdown()
        decode.assert_not_called()
        encode.assert_not_called()
        assert torch.equal(clip_backend.lookup(req), output.output)

    def test_late_image_cannot_update_replacement(self, clip_backend, monkeypatch):
        started, release = Event(), Event()

        def encode(image):
            started.set()
            release.wait(5)
            return torch.tensor([1.0, 0.0])

        monkeypatch.setattr(clip_backend, "_encode_image_cpu", encode)
        try:
            store_one(clip_backend, make_req(), torch.ones(1, 3, 2, 2))
            assert started.wait(2)
            original = next(iter(clip_backend.cache_store._store.values()))
            clip_backend._full_clip_model = None
            store_one(clip_backend, make_req(), torch.zeros(1, 3, 2, 2))
        finally:
            release.set()
        clip_backend.shutdown()
        entry = next(iter(clip_backend.cache_store._store.values()))
        assert entry is not original and entry.image_embedding is None
        assert torch.all(entry.latents == 0)


class TestMergeHitOutputs:
    def test_merge_preserves_positions(self, backend):
        # Original batch had 3 requests: idx0/idx2 computed, idx1 was a hit.
        # merge restores the original batch length and positions.
        computed = [
            DiffusionOutput(output=torch.tensor([1.0])),
            DiffusionOutput(output=torch.tensor([2.0])),
        ]
        hits = [(1, DiffusionOutput(output=torch.tensor([99.0])))]  # hit at index 1
        merged = backend.merge_hit_outputs(computed, hits)
        assert len(merged) == 3
        assert torch.equal(merged[0].output, torch.tensor([1.0]))
        assert torch.equal(merged[1].output, torch.tensor([99.0]))
        assert torch.equal(merged[2].output, torch.tensor([2.0]))

    def test_no_hits_passthrough(self, backend):
        computed = [DiffusionOutput(output=torch.tensor([1.0]))]
        assert backend.merge_hit_outputs(computed, []) is computed


class TestResumePath:
    @pytest.mark.parametrize(
        ("steps", "similarity", "expected"),
        [(1, 1.0, 0), (5, 1.0, 2), (8, 0.8, 4), (20, 0.74, 0), (20, 0.75, 5), (20, 1.0, 10)],
    )
    def test_skip_bounds(self, backend, steps, similarity, expected):
        assert backend.compute_skip_steps(similarity, steps) == expected

    def test_skip_leaves_work_at_full_ratio_and_threshold(self, backend):
        backend._clip_max_skip_ratio = 1.0
        backend._clip_threshold = 1.0
        assert backend.compute_skip_steps(1.0, 5) == 4
        backend._cache_store._max_stored_steps = 2
        assert backend.compute_skip_steps(1.0, 5) == 2

    def test_resume_uses_step_latents(self, backend):
        from vllm_omni.diffusion.cache.inter_request.cache_store import (
            StepLatentData,
            build_cache_key_from_request,
        )

        req = make_req()
        steps = [StepLatentData(step_index=i, timestep=float(20 - i), latent=torch.full((1, 2), i)) for i in range(6)]
        key = build_cache_key_from_request(req, backend._pipeline, model_digest=backend._model_digest)
        backend._cache_store.put(key, torch.full((2, 2), 5.0), step_latents=steps)

        req2 = make_req()
        req2.sampling_params.resume_from_step = 3
        hits, remaining = backend.short_circuit_requests([req2], target_device=None)
        # resume requests stay in the batch with resume_latents populated
        assert hits == []
        assert len(remaining) == 1
        assert remaining[0].sampling_params.resume_latents is not None
        assert torch.equal(remaining[0].sampling_params.resume_latents, torch.full((1, 2), 2.0))

    def test_resume_rejects_a_batch_recorded_under_one_request(self, backend):
        from vllm_omni.diffusion.cache.inter_request.cache_store import StepLatentData

        req = make_req(resume_from_step=1)
        backend.store(req, torch.ones(1, 2), step_latents=[StepLatentData(0, 20.0, torch.ones(2, 2))])
        hits, remaining = backend.short_circuit_requests([req], target_device=None)
        assert hits == [] and remaining == [req]
        assert req.sampling_params.resume_from_step == 0
        assert req.sampling_params.resume_latents is None


class TestEnableGuards:
    def test_qwen_resume_requires_the_wired_loop_and_deterministic_scheduler(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
        from vllm_omni.diffusion.models.qwen_image_21.cfg_parallel import QwenImage21CFGParallelMixin

        req = make_req()
        pipeline = object.__new__(QwenImagePipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.scheduler = FlowMatchEulerDiscreteScheduler()
        assert pipeline.supports_cached_step_resume(req)
        pipeline.scheduler = FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)
        assert not pipeline.supports_cached_step_resume(req)
        assert hasattr(QwenImage21CFGParallelMixin, "register_diffuse_step_hook")
        assert not hasattr(QwenImage21CFGParallelMixin, "supports_cached_step_resume")

    def test_registration_only_pipeline_uses_exact_outputs(self, monkeypatch):
        from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin

        pipeline = ProgressBarMixin()
        backend = InterRequestCacheBackend(DiffusionCacheConfig(inter_request_clip_model_path="unused"))
        monkeypatch.setattr(backend, "_init_clip_encoder", lambda: pytest.fail("unsupported loop loaded CLIP"))
        backend.enable(pipeline)
        try:
            assert backend.recorder is None
            result = torch.ones(1, 2)
            backend.store(make_req(), result)
            hits, remaining = backend.short_circuit_requests([make_req()], None)
            assert not remaining and torch.equal(hits[0][1].output, result)
            req = make_req(prompt="similar prompt", resume_from_step=1, resume_latents=result)
            assert backend.short_circuit_requests([req], None) == ([], [req])
            assert req.sampling_params.resume_from_step == 0
            assert req.sampling_params.resume_latents is None
        finally:
            backend.shutdown()

    def test_pipeline_without_step_hook_bypasses_cache(self):
        b = InterRequestCacheBackend(DiffusionCacheConfig())
        b.enable(SimpleNamespace())
        try:
            assert not b.is_enabled()
            reqs = [make_req()]
            assert b.short_circuit_requests(reqs, target_device=None) == ([], reqs)
        finally:
            b.shutdown()

    @pytest.fixture
    def tiled_pipeline(self):
        from vllm_omni.diffusion.data import DiffusionParallelConfig

        pipeline = FakePipeline()
        pipeline.od_config = OmniDiffusionConfig(
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=2, vae_patch_parallel_size=2),
        )
        return pipeline

    def test_tiled_vae_disables_backend(self, tiled_pipeline, monkeypatch):
        from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

        b = InterRequestCacheBackend(DiffusionCacheConfig())
        b.enable(tiled_pipeline)
        assert b.enabled is False
        assert b.recorder is None
        assert tiled_pipeline._diffuse_step_hooks == []
        for is_dummy in (True, False):
            b.before_diffuse(is_dummy=is_dummy)
            b.after_diffuse(is_dummy=is_dummy)
        hits, remaining = b.short_circuit_requests([make_req()], target_device=None)
        assert hits == [] and len(remaining) == 1
        shutdown = Mock(wraps=b.shutdown)
        monkeypatch.setattr(b, "shutdown", shutdown)
        runner = object.__new__(DiffusionModelRunner)
        runner.cache_backend = b
        runner.shutdown()
        runner.shutdown()
        shutdown.assert_called_once_with()

    def test_tiled_vae_preserves_composite_refresh(self, tiled_pipeline, monkeypatch):
        from vllm_omni.diffusion.cache.composite_backend import CompositeCacheBackend
        from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

        b = CompositeCacheBackend(DiffusionCacheConfig())
        dit = b.cache_dit_backend
        monkeypatch.setattr(dit, "enable", lambda pipeline: setattr(dit, "enabled", True))
        refresh = Mock()
        monkeypatch.setattr(dit, "refresh", refresh)
        b.enable(tiled_pipeline)
        assert b.recorder is None
        assert b.is_enabled()
        runner = SimpleNamespace(cache_backend=b, pipeline=tiled_pipeline)
        DiffusionModelRunner._refresh_cache_for_requests(runner, [make_req()], od_config=tiled_pipeline.od_config)
        refresh.assert_called_once_with(tiled_pipeline, 20, True)
        b.shutdown()


class TestPostForwardStoreGuards:
    def test_empty_tensor_placeholder_not_stored(self, backend):
        req = make_req()
        out = DiffusionOutput(output=torch.zeros(0))  # non-owner rank placeholder
        backend.post_forward_store([req], [out], target_device=None, runner=None)
        hits, remaining = backend.short_circuit_requests([make_req()], target_device=None)
        assert hits == [] and len(remaining) == 1

    def test_untagged_empty_cache_entry_is_a_miss(self, backend):
        req = make_req()
        backend.store(req, torch.empty(0))
        assert backend.short_circuit_requests([req], target_device=None) == ([], [req])

    def test_missing_output_not_stored(self, backend):
        req = make_req()
        out = DiffusionOutput(output=None)
        backend.post_forward_store([req], [out], target_device=None, runner=None)
        hits, remaining = backend.short_circuit_requests([make_req()], target_device=None)
        assert hits == [] and len(remaining) == 1


class TestCollateResumeState:
    def _batch(self, specs):
        from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

        reqs = []
        for i, (step, latents) in enumerate(specs):
            sp = SimpleNamespace(
                resume_from_step=step,
                resume_latents=latents,
                generator=None,
            )
            reqs.append(SimpleNamespace(request_id=f"r{i}", prompt="p", sampling_params=sp))
        return DiffusionRequestBatch(requests=reqs)

    def test_single_resume(self):
        batch = self._batch([(3, torch.zeros(1, 2, 2))])
        step, latents = batch.collate_resume_state()
        assert step == 3
        assert latents.shape == (1, 2, 2)

    def test_all_zero_returns_none(self):
        batch = self._batch([(0, None), (0, None)])
        assert batch.collate_resume_state() == (0, None)

    def test_equal_steps_collate(self):
        batch = self._batch([(3, torch.zeros(1, 2, 2)), (3, torch.ones(1, 2, 2))])
        step, latents = batch.collate_resume_state()
        assert step == 3
        assert latents.shape == (2, 2, 2)
        assert torch.equal(latents[1], torch.ones(2, 2))

    def test_mixed_steps_fallback_to_full(self):
        batch = self._batch([(3, torch.zeros(1, 2, 2)), (0, None)])
        assert batch.collate_resume_state() == (0, None)

    def test_missing_latents_fallback(self):
        batch = self._batch([(3, None), (3, torch.zeros(1, 2, 2))])
        assert batch.collate_resume_state() == (0, None)
