# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the inter-request DiT cache store (CPU-only).

Covers the defect classes found in review:
- cache-key construction: prompt forms, seedless requests, image conditioning,
  model-digest namespacing
- semantic search: hybrid/text-only groups, threshold and dimension filters
- eviction + memory accounting (plain and LMCache-shell modes with a fake engine)
- LMCache recovery of step latents from a shell
- persistence round-trip (save_to_disk / load_from_disk)
"""

import asyncio
import hashlib
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.cache.inter_request.cache_store import (
    CacheKey,
    DiTCacheStore,
    StepLatentData,
    build_cache_key_from_request,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def make_key(prompt="a cat", seed=42, **kw):
    defaults = dict(
        negative_prompt="",
        height=480,
        width=832,
        num_inference_steps=40,
        guidance_scale=4.0,
        true_cfg_scale=1.0,
        sigmas=None,
        max_sequence_length=None,
        num_images_per_prompt=1,
        num_frames=81,
    )
    defaults.update(kw)
    return CacheKey(prompt=prompt, seed=seed, **defaults)


def make_req(
    prompt="a cat",
    seed=42,
    generator=None,
    height=480,
    width=832,
    steps=40,
    frames=81,
):
    return SimpleNamespace(
        prompt=prompt,
        sampling_params=SimpleNamespace(
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=4.0,
            guidance_scale_provided=True,
            true_cfg_scale=1.0,
            seed=seed,
            generator=generator,
            sigmas=None,
            max_sequence_length=None,
            num_outputs_per_prompt=1,
            num_frames=frames,
        ),
    )


class FakePipeline:
    pass


class TestBuildCacheKey:
    def test_transported_generator_without_request_seed_flag_bypasses_cache(self):
        req = make_req(seed=42)
        req.sampling_params.generator_provided = True
        assert build_cache_key_from_request(req, FakePipeline()) is None

    def test_str_prompt_with_seed(self):
        key = build_cache_key_from_request(make_req(), FakePipeline())
        assert key is not None
        assert key.seed == 42

    def test_dict_prompt_with_negative(self):
        key = build_cache_key_from_request(
            make_req(prompt={"prompt": "a cat", "negative_prompt": "blurry"}),
            FakePipeline(),
        )
        assert key is not None
        assert key.negative_prompt == "blurry"

    def test_seedless_request_returns_none(self):
        # Unseeded requests must not be cached: identical prompts would all
        # hit the first request's output and become deterministic.
        assert build_cache_key_from_request(make_req(seed=None), FakePipeline()) is None

    def test_seedless_with_generator_returns_none(self):
        gen = torch.Generator().manual_seed(1234)
        key = build_cache_key_from_request(make_req(seed=None, generator=gen), FakePipeline())
        assert key is None

    def test_image_conditioned_prompt_returns_none(self):
        # edit / i2v requests carry multi_modal_data; the conditioning image is
        # not part of the key so reuse must be refused.
        req = make_req(prompt={"prompt": "edit this", "multi_modal_data": {"image": "x.png"}})
        assert build_cache_key_from_request(req, FakePipeline()) is None

    def test_prompt_embeds_returns_none(self):
        req = make_req(prompt={"prompt": "x", "prompt_embeds": torch.zeros(1, 8)})
        assert build_cache_key_from_request(req, FakePipeline()) is None

    def test_non_text_prompt_returns_none(self):
        # OmniTokensPrompt / structured prompt objects have no text identity.
        req = make_req(prompt={"prompt_token_ids": [1, 2, 3]})
        assert build_cache_key_from_request(req, FakePipeline()) is None
        req = make_req(prompt=SimpleNamespace(kind="custom"))
        assert build_cache_key_from_request(req, FakePipeline()) is None

    def test_model_digest_namespaces_keys(self):
        k1 = build_cache_key_from_request(make_req(), FakePipeline(), model_digest="aaa")
        k2 = build_cache_key_from_request(make_req(), FakePipeline(), model_digest="bbb")
        assert k1.to_hash() != k2.to_hash()
        # Same digest → stable hash
        k3 = build_cache_key_from_request(make_req(), FakePipeline(), model_digest="aaa")
        assert k1.to_hash() == k3.to_hash()


def _request(prompt=None, **options):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    params = OmniDiffusionSamplingParams(**({"seed": 42} | options))
    return OmniDiffusionRequest(
        prompt={"prompt": "a cat", "negative_prompt": "blurry"} if prompt is None else prompt,
        sampling_params=params,
        request_id="key-regression",
    )


class TestRequestTrajectoryIdentity:
    @pytest.mark.parametrize(
        "override",
        [
            {"num_inference_steps": 50},  # Wan defaults to 40.
            {"guidance_scale": 1.0},  # The request object auto-fills 1; Wan defaults to 4.
            {"true_cfg_scale": 1.0},  # Qwen uses 4 with a negative prompt.
            {"guidance_scale_2": 1.0},
            {"guidance_scale": 0.0},
            {"boundary_ratio": 0.5},
            {"extra_args": {"flow_shift": 4.0}},
            {"extra_args": {"sample_solver": "euler"}},
            {"sigmas": [1.0, 0.5]},
        ],
    )
    def test_distinct_settings_do_not_match_exact_or_semantic(self, override):
        pipeline = FakePipeline()
        base = build_cache_key_from_request(_request(), pipeline)
        changed_req = _request(**override)
        changed = build_cache_key_from_request(changed_req, pipeline)
        assert changed.to_hash() != base.to_hash()

        store = DiTCacheStore()
        embedding = torch.tensor([1.0, 0.0])
        try:
            store.put(base, torch.ones(1), clip_embedding=embedding)
            assert store.get(changed) is None
            assert store.semantic_search(embedding, required_key=changed)[3] is None
            assert store.semantic_search(embedding, required_key=base)[3] == "a cat"
        finally:
            store.close()

    def test_wan_default_frame_count_cannot_replay_a_single_frame(self):
        pipeline = FakePipeline()
        single = build_cache_key_from_request(_request(num_frames=1), pipeline)
        for frames in (None, 0):
            # effective_wan_dimensions uses 81 frames for both values.
            key = build_cache_key_from_request(_request(num_frames=frames), pipeline)
            assert key.to_hash() != single.to_hash()

    @pytest.mark.parametrize("seed", [None, 42])
    def test_user_generators_are_never_reused(self, seed):
        pipeline = FakePipeline()
        generator = torch.Generator().manual_seed(142)
        for rng in (generator, [generator]):
            req = _request(seed=seed, generator=rng)
            assert build_cache_key_from_request(req, pipeline) is None
            torch.randn(1, generator=generator)
            assert build_cache_key_from_request(req, pipeline) is None

    @pytest.mark.parametrize("as_dict", [False, True], ids=["dataclass", "dict"])
    @pytest.mark.parametrize(
        ("seed", "generator_kind", "expected_seed"),
        [
            (42, None, 42),
            (None, None, None),
            (None, "single", 142),
            (None, "advanced", 142),
            (42, "single", 42),
            (None, "list", 142),
        ],
        ids=["explicit-seed", "unseeded", "generator", "advanced-generator", "seed-and-generator", "generator-list"],
    )
    def test_stage_transport_preserves_cache_seed_provenance(self, seed, generator_kind, expected_seed, as_dict):
        from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
        from vllm_omni.diffusion.stage_diffusion_proc import StageDiffusionProc
        from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        from vllm_omni.outputs import OmniRequestOutput

        requests = []

        class CaptureEngine:
            async def step_streaming(self, request):
                requests.append(request)
                yield [OmniRequestOutput.from_diffusion(request_id=request.request_id, images=[])]

        stage = object.__new__(StageDiffusionProc)
        stage._engine = CaptureEngine()
        generator = torch.Generator().manual_seed(142) if generator_kind is not None else None
        if generator_kind == "advanced":
            torch.randn(1, generator=generator)
        if generator_kind == "list":
            generator = [generator, torch.Generator().manual_seed(143)]
        params = OmniDiffusionSamplingParams(seed=seed, generator=generator)
        wire_params = StageDiffusionClient._sampling_params_to_dict(vars(params) if as_dict else params)
        payload = OmniMsgpackDecoder().decode(OmniMsgpackEncoder().encode(wire_params))

        assert payload["seed"] == expected_seed
        assert "generator" not in payload
        asyncio.run(stage._process_request("key-regression", "a cat", payload))
        (request,) = requests
        key = build_cache_key_from_request(request, FakePipeline())

        if seed is not None and generator is None:
            assert key is not None
            assert (
                key.to_hash()
                == build_cache_key_from_request(_request(prompt="a cat", seed=seed), FakePipeline()).to_hash()
            )
        else:
            assert key is None

    def test_worker_created_rng_preserves_the_seed_identity(self):
        from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

        runner = object.__new__(DiffusionModelRunner)
        runner.device = torch.device("cpu")
        runner.kv_transfer_manager = None
        runner._maybe_recv_stage_payload = lambda req: None
        pipeline = FakePipeline()
        req = _request(generator_device="cpu")
        before = build_cache_key_from_request(req, pipeline)
        runner._prepare_request_for_forward(req, od_config=None)
        assert req.sampling_params.generator.initial_seed() == req.sampling_params.seed
        torch.randn(1, generator=req.sampling_params.generator)
        assert build_cache_key_from_request(req, pipeline) == before
        assert before.to_hash() != build_cache_key_from_request(_request(generator_device="npu"), pipeline).to_hash()

        unseeded = _request(seed=None)
        assert unseeded.sampling_params.seed is not None
        runner._prepare_request_for_forward(unseeded, od_config=None)
        assert build_cache_key_from_request(unseeded, pipeline) is None

        late = _request()
        late.sampling_params.generator = torch.Generator().manual_seed(987)
        runner._prepare_request_for_forward(late, od_config=None)
        assert build_cache_key_from_request(late, pipeline) is None

    def test_backend_semantic_lookup_respects_conditioning(self, monkeypatch):
        from tests.diffusion.cache.test_inter_request_backend import FakePipeline as HookPipeline
        from vllm_omni.diffusion.cache.inter_request.backend import InterRequestCacheBackend
        from vllm_omni.diffusion.data import DiffusionCacheConfig

        backend = InterRequestCacheBackend(DiffusionCacheConfig())
        backend.enable(HookPipeline())
        backend._clip_model = object()
        embedding = torch.tensor([1.0, 0.0])
        monkeypatch.setattr(backend, "encode_prompt", lambda prompt: embedding)
        try:
            source = _request(guidance_scale=4.0, true_cfg_scale=4.0)
            key = build_cache_key_from_request(source, backend._pipeline, model_digest=backend._model_digest)
            backend.cache_store.put(key, torch.ones(1), clip_embedding=embedding)
            for request in (
                _request(guidance_scale=3.0, true_cfg_scale=4.0),
                _request(guidance_scale=4.0, true_cfg_scale=3.0),
                _request({"prompt": "a cat", "negative_prompt": "dark"}, guidance_scale=4.0, true_cfg_scale=4.0),
            ):
                assert backend.semantic_lookup(request)[0] is None
            compatible = _request(
                {"prompt": "a kitten", "negative_prompt": "blurry"}, guidance_scale=4.0, true_cfg_scale=4.0
            )
            assert backend.semantic_lookup(compatible)[3] == "a cat"
        finally:
            backend.shutdown()

    def test_empty_negative_prompt_is_distinct_from_omission(self):
        # An explicitly empty string enables Qwen's negative conditioning branch.
        pipe = FakePipeline()
        a = build_cache_key_from_request(_request("test"), pipe)
        b = build_cache_key_from_request(_request({"prompt": "test", "negative_prompt": ""}), pipe)
        assert a.to_hash() != b.to_hash()

    def test_legacy_snapshot_cannot_resurface_as_semantic_hit(self, tmp_path):
        key = make_key()
        old = asdict(key)
        for name in ("guidance_scale_2", "boundary_ratio", "fps", "generator_device", "extra_args_json"):
            del old[name]
        old_hash = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
        embedding = torch.tensor([1.0, 0.0])
        torch.save(
            dict(
                cache_key=old,
                latents=torch.ones(1),
                step_latents=[],
                metadata=None,
                clip_embedding=embedding,
                image_embedding=None,
            ),
            tmp_path / f"{old_hash}.pt",
        )
        store = DiTCacheStore()
        try:
            assert old_hash != key.to_hash()
            assert store.load_from_disk(tmp_path) == 0
            assert store.get(key) is None
            assert store.semantic_search(embedding, required_key=key)[3] is None
        finally:
            store.close()


class TestModelStorageIdentity:
    def _open(self, directory, monkeypatch, *, composite=False, threshold=0.24, fixed=False, **model_config):
        from tests.diffusion.cache.test_inter_request_backend import FakePipeline
        from vllm_omni.diffusion.cache.composite_backend import CompositeCacheBackend
        from vllm_omni.diffusion.cache.inter_request.backend import InterRequestCacheBackend
        from vllm_omni.diffusion.data import DiffusionCacheConfig, OmniDiffusionConfig

        checkpoint = directory / "checkpoint"
        checkpoint.mkdir(exist_ok=True)
        config = DiffusionCacheConfig(
            inter_request_persistent_cache_dir=str(directory / "cache"), residual_diff_threshold=threshold
        )
        pipeline = FakePipeline()
        pipeline.diffusion_lora_fixed_adapter = fixed
        pipeline.od_config = OmniDiffusionConfig(model=str(checkpoint), **model_config)
        if composite:
            backend = CompositeCacheBackend(config)
            monkeypatch.setattr(backend.cache_dit_backend, "enable", lambda pipeline: None)
        else:
            backend = InterRequestCacheBackend(config)
        backend.enable(pipeline)
        return backend

    @pytest.mark.parametrize(
        ("original", "other"),
        [
            ({"dtype": torch.bfloat16}, {"dtype": torch.float32}),
            ({"revision": "a"}, {"revision": "b"}),
            ({}, {"quantization_config": {"method": "int8"}}),
            (
                {"quantization_config": {"method": "int8", "ignored_layers": ["linear1"]}},
                {"quantization_config": {"method": "int8", "ignored_layers": ["linear2"]}},
            ),
            ({}, {"composite": True}),
            ({"composite": True, "threshold": 0.1}, {"composite": True, "threshold": 0.5}),
            ({"fixed": True, "lora_path": "a"}, {"fixed": True, "lora_path": "b"}),
            ({"lora_backend": "distill", "lora_path": "a"}, {"lora_backend": "distill", "lora_path": "b"}),
            ({"lora_application": "merged", "lora_path": "a"}, {"lora_application": "merged", "lora_path": "b"}),
            ({"fixed": True, "lora_path": "a"}, {"fixed": True, "lora_path": "a", "lora_scale": 0.5}),
            ({"lora_backend": "distill", "lora_path": "a"}, {"lora_path": "a"}),
            ({"lora_application": "merged", "lora_path": "a"}, {"lora_path": "a"}),
            ({"fixed": True, "lora_path": "a"}, {"lora_path": "a"}),
            ({"fixed": True, "lora_path": "a"}, {}),
        ],
        ids=[
            "dtype",
            "revision",
            "quantization",
            "quantization-options",
            "backend",
            "cache-dit-options",
            "lora-fixed",
            "lora-distill",
            "lora-merged",
            "lora-scale",
            "lora-backend",
            "lora-application",
            "lora-unpinned",
            "lora-removed",
        ],
    )
    def test_reopen_same_directory(self, tmp_path, monkeypatch, original, other):
        request, result = _request(), torch.tensor([4.0])
        writer = self._open(tmp_path, monkeypatch, **original)
        writer.store(request, result)
        writer.shutdown()

        other_reader = self._open(tmp_path, monkeypatch, **other)
        try:
            assert other_reader.lookup(request) is None
        finally:
            other_reader.shutdown()
        same_reader = self._open(tmp_path, monkeypatch, **original)
        try:
            assert torch.equal(same_reader.lookup(request), result)
        finally:
            same_reader.shutdown()

    def test_opaque_quantization_state_stays_in_memory(self, tmp_path, monkeypatch):
        from vllm_omni.quantization.int8_config import DiffusionInt8Config

        quantization = DiffusionInt8Config()
        quantization.custom_runtime_state = object()
        writer = self._open(tmp_path, monkeypatch, quantization_config=quantization)
        req, result = _request(), torch.tensor([3.0])
        try:
            writer.store(req, result)
            assert torch.equal(writer.lookup(req), result)
        finally:
            writer.shutdown()
        assert not (tmp_path / "cache").exists()


class TestEvictionAndAccounting:
    def test_plain_eviction_drops_oldest_entirely(self):
        store = DiTCacheStore(max_entries=2, max_memory_gb=1.0)
        store.put(make_key(prompt="a"), torch.zeros(1))
        store.put(make_key(prompt="b"), torch.zeros(1))
        store.put(make_key(prompt="c"), torch.zeros(1))
        assert store.size == 2
        # "a" was evicted entirely
        assert store.get(make_key(prompt="a")) is None
        assert store.get(make_key(prompt="c")) is not None

    def test_memory_budget_evicts(self):
        a, b = make_key("a"), make_key("b")
        latent = torch.ones(4)
        store = DiTCacheStore(max_memory_gb=latent.nbytes / 1024**3)
        store.put(a, latent)
        assert torch.equal(store.get(a), latent)
        store.put(b, latent)
        assert store.get(a) is None
        assert torch.equal(store.get(b), latent)
        assert store._current_memory_bytes == latent.nbytes

    @pytest.mark.parametrize("mode", ["put", "restore", "restore_with_tier"])
    def test_oversized_entry_preserves_cached_key(self, tmp_path, mode):
        a, b = make_key("a"), make_key("b")
        small, large = torch.ones(4), torch.ones(5)
        engine = FakeLMCache() if mode == "restore_with_tier" else None
        store = DiTCacheStore(max_memory_gb=small.nbytes / 1024**3, lmcache_engine=engine)
        store.put(a, small)
        if mode != "put":
            writer = DiTCacheStore()
            writer.put(b, large)
            assert writer.save_to_disk(tmp_path) == 1
            assert store.load_from_disk(tmp_path) == 0
        else:
            store.put(b, large)
        assert store.get(b) is None
        assert torch.equal(store.get(a), small)
        assert store._current_memory_bytes == small.nbytes

    def test_optional_image_does_not_displace_a_full_entry(self):
        store = DiTCacheStore(max_memory_gb=16 / 1024**3)
        key = make_key()
        data = torch.ones(2)
        store.put(key, data, clip_embedding=data)
        assert not store.update_image_embedding(key.to_hash(), data)
        assert torch.equal(store.get(key), data)
        assert store._current_memory_bytes == 16

    def test_lmcache_entry_limit_keeps_hot_entries(self):
        store = DiTCacheStore(max_entries=2, lmcache_engine=FakeLMCache())
        keys = [make_key("a"), make_key("b")]
        for key in keys:
            store.put(key, torch.ones(4))
        assert store.stats()["shells_latents_evicted"] == 0
        assert all(store.get(key) is not None for key in keys)

    def test_lmcache_mode_keeps_shell(self):
        # Zero CPU budget in LMCache mode: heavy tensors drop on every put
        # (they are tiered to disk), but the embedding shell stays searchable.
        store = DiTCacheStore(max_entries=10, max_memory_gb=0.0, lmcache_engine=object())
        store.put(make_key(prompt="a"), torch.zeros(2, 2))
        entry = next(iter(store._store.values()))
        assert entry.latents is None
        assert entry.cache_key is not None
        # shell remains present (searchable)
        assert store.size == 1


class FakeLMCache:
    """Minimal in-memory stand-in for ECCacheEngine."""

    def __init__(self):
        self.data = {}

    def put(self, key, tensor):
        self.data[key] = tensor.detach().clone()
        return True

    def get(self, key, device="cpu"):
        return self.data.get(key)


class TestLMCacheStepRecovery:
    def test_get_step_latents_rebuilds_from_meta(self):
        engine = FakeLMCache()
        store = DiTCacheStore(max_entries=10, max_memory_gb=1.0, lmcache_engine=engine)
        steps = [StepLatentData(step_index=i, timestep=float(40 - i), latent=torch.full((2, 2), i)) for i in range(3)]
        key = make_key(prompt="vid")
        store.put(key, torch.zeros(2, 2), step_latents=steps)
        store.close()
        generation = store._store[key.to_hash()].step_storage_key
        assert f"{generation}:steps_meta" in engine.data
        assert f"{generation}:step_0000" in engine.data

        # Simulate eviction to shell
        entry = store._store[key.to_hash()]
        entry.step_latents = None

        recovered = store.get_step_latents(key)
        assert recovered is not None
        assert [s.step_index for s in recovered] == [0, 1, 2]
        assert torch.equal(recovered[1].latent, torch.full((2, 2), 1.0))

    def test_shell_recovery_of_final_latent_requires_disk(self):
        # Final latents are torch.save-only; without final_disk_dir a shell
        # with a missing file must NOT recover from LMCache (no :final key).
        engine = FakeLMCache()
        store = DiTCacheStore(max_entries=10, max_memory_gb=1.0, lmcache_engine=engine)
        key = make_key(prompt="x")
        store.put(key, torch.full((2, 2), 7.0))
        entry = store._store[key.to_hash()]
        entry.latents = None
        assert store.get(key) is None  # no final_direct dir → miss, no crash


class TestSemanticSearch:
    def _store_with_entries(self):
        store = DiTCacheStore(max_entries=10, max_memory_gb=1.0)

        def emb(v):
            t = torch.zeros(8)
            t[0] = v
            return t / t.norm()

        store.put(make_key(prompt="cat on sofa"), torch.zeros(2), clip_embedding=emb(1.0))
        store.put(make_key(prompt="dog on sofa"), torch.zeros(2), clip_embedding=emb(-1.0))
        return store, emb

    def test_best_match_and_threshold(self):
        store, emb = self._store_with_entries()
        latents, steps, sim, cached_prompt, _ = store.semantic_search(emb(0.9), threshold=0.5)
        assert latents is not None
        assert cached_prompt == "cat on sofa"
        assert sim > 0.9

    def test_below_threshold_misses(self):
        store, emb = self._store_with_entries()
        # orthogonal query
        q = torch.zeros(8)
        q[1] = 1.0
        latents, _, sim, _, _ = store.semantic_search(q, threshold=0.99)
        assert latents is None

    def test_dimension_filter_excludes_mismatched_entries(self):
        store, emb = self._store_with_entries()
        # require a height that no entry has
        latents, _, _, _, _ = store.semantic_search(emb(1.0), threshold=0.1, required_height=9999)
        assert latents is None

    def test_hybrid_group_when_image_embedding_present(self):
        store, emb = self._store_with_entries()
        dog_hash = next(kh for kh, e in store._store.items() if e.cache_key.prompt == "dog on sofa")
        img_emb = torch.zeros(8)
        img_emb[0] = 1.0
        img_emb = img_emb / img_emb.norm()
        assert store.update_image_embedding(dog_hash, img_emb)

        # Query aligned with the dog's *image* embedding and anti-aligned with
        # its text embedding: hybrid score = t2t * sigmoid_penalty(t2i) < t2t.
        latents, _, sim, prompt, mtype = store.semantic_search(emb(0.9), threshold=0.1)
        # the cat entry (text-aligned, no image) wins with its full t2t score
        assert prompt == "cat on sofa"
        assert mtype == "text-text"


class TestPersistenceRoundTrip:
    def test_save_load_roundtrip(self, tmp_path):
        store = DiTCacheStore(max_entries=10, max_memory_gb=1.0)
        key = make_key(prompt="persist me")
        # Embeddings are L2-normalized at encode time in the production path;
        # store one the same way here.
        emb = torch.zeros(8) + 1e-3
        emb = emb / emb.norm()
        store.put(key, torch.full((2, 2), 3.0), clip_embedding=emb)
        n = store.save_to_disk(tmp_path)
        assert n == 1

        store2 = DiTCacheStore(max_entries=10, max_memory_gb=1.0)
        loaded = store2.load_from_disk(tmp_path)
        assert loaded == 1
        out = store2.get(key)
        assert out is not None
        assert torch.equal(out, torch.full((2, 2), 3.0))
        # restored embeddings remain searchable
        latents, _, _, prompt, _ = store2.semantic_search(emb, threshold=0.5)
        assert prompt == "persist me"


class TestMatrixGrowthAlignment:
    def test_churn_reuses_rows(self):
        store = DiTCacheStore(max_entries=1, max_memory_gb=1.0)
        store._ROW_CHUNK = 2
        text = torch.tensor([1.0, 0.0])
        latent = torch.zeros(2)
        for i in range(16):
            # Alternate overwriting the same key and evicting it for a new key.
            key = make_key(prompt=f"p{i // 2}")
            store.put(key, latent, clip_embedding=text)
            assert store._next_row == 1
            assert store._capacity == 2
            assert store._key_rows == {key.to_hash(): 0}
            assert store._img_matrix[0].count_nonzero().item() == 0
            assert store.semantic_search(text, threshold=0.9)[3] == key.prompt
            assert store._current_memory_bytes == latent.nbytes + text.nbytes
            for image in (text, text.half()):
                assert store.update_image_embedding(key.to_hash(), image)
                assert store._current_memory_bytes == latent.nbytes + text.nbytes + image.nbytes
        store.clear()
        store.put(make_key(prompt="fresh"), latent, clip_embedding=text)
        assert store.semantic_search(text, threshold=0.9)[3] == "fresh"

    def test_row_keys_aligned_past_chunk_growth(self):
        """Rows must stay aligned with _row_keys after capacity growth (P1).

        _ROW_CHUNK is 512; the 513rd insertion grows the matrices and pads
        _row_keys. Keys must be assigned by matrix row, not appended.
        """
        store = DiTCacheStore(max_entries=10_000, max_memory_gb=1.0)

        def basis(i, dim=600):
            t = torch.zeros(dim)
            t[i] = 1.0
            return t

        keys = []
        for i in range(530):
            k = make_key(prompt=f"p{i}")
            store.put(k, torch.zeros(2, 2), clip_embedding=basis(i))
            keys.append(k)
        assert store._next_row == 530
        assert len(store._row_keys) == store._capacity
        # Every key sits at its matrix row.
        for row, k in enumerate(keys):
            assert store._row_keys[row] == k.to_hash()
            assert store._key_rows[k.to_hash()] == row
        # The 513rd entry (first after growth) is searchable and matches itself.
        q = basis(512)
        latents, _, sim, prompt, _ = store.semantic_search(q, threshold=0.9)
        assert prompt == "p512"
        assert sim > 0.99


class TestKeyIdentity:
    def test_lora_digest_separates_keys(self):
        from vllm_omni.lora.request import LoRARequest

        def key(path="adapter-a", scale=0.8):
            adapter = LoRARequest("style", 7, path) if path else None
            req = _request(lora_request=adapter, lora_scale=scale)
            return build_cache_key_from_request(req, FakePipeline()).to_hash()

        first = key()
        assert first == key()
        assert len({first, key(path=None), key(path="adapter-b"), key(scale=0.5)}) == 4
        listed = _request(lora_request=[LoRARequest("style", 7, "adapter-a")])
        assert build_cache_key_from_request(listed, FakePipeline()) is None

    def test_output_type_separates_keys(self):
        req_img = make_req()
        req_img.sampling_params.output_type = "default"
        req_lat = make_req()
        req_lat.sampling_params.output_type = "latent"
        k_img = build_cache_key_from_request(req_img, FakePipeline())
        k_lat = build_cache_key_from_request(req_lat, FakePipeline())
        assert k_img.output_type == "default"
        assert k_lat.output_type == "latent"
        assert k_img.to_hash() != k_lat.to_hash()


class TestSemanticScheduleAndLoraFilters:
    def _store(self):
        store = DiTCacheStore(max_entries=10, max_memory_gb=1.0)

        def emb(v):
            t = torch.zeros(8)
            t[0] = v
            return t / t.norm()

        return store, emb

    def test_different_step_count_rejected(self):
        store, emb = self._store()
        store.put(make_key(prompt="a", num_inference_steps=40), torch.zeros(2), clip_embedding=emb(1.0))
        # 20-step request must NOT match a 40-step trajectory anymore
        lat, _, _, _, _ = store.semantic_search(emb(1.0), threshold=0.5, required_num_inference_steps=20)
        assert lat is None
        # same step count still matches
        lat, _, _, prompt, _ = store.semantic_search(emb(1.0), threshold=0.5, required_num_inference_steps=40)
        assert prompt == "a"

    def test_sigmas_mismatch_rejected(self):
        store, emb = self._store()
        store.put(
            make_key(prompt="a", sigmas=tuple([0.9, 0.5, 0.1])),
            torch.zeros(2),
            clip_embedding=emb(1.0),
        )
        lat, _, _, _, _ = store.semantic_search(
            emb(1.0),
            threshold=0.5,
            required_num_inference_steps=40,
            required_sigmas=(0.9, 0.5, 0.2),
        )
        assert lat is None
        lat, _, _, prompt, _ = store.semantic_search(
            emb(1.0),
            threshold=0.5,
            required_num_inference_steps=40,
            required_sigmas=(0.9, 0.5, 0.1),
        )
        assert prompt == "a"

    def test_lora_digest_mismatch_rejected(self):
        store, emb = self._store()
        store.put(
            make_key(prompt="a", lora_digest="loraA:1:0.5"),
            torch.zeros(2),
            clip_embedding=emb(1.0),
        )
        lat, _, _, _, _ = store.semantic_search(emb(1.0), threshold=0.5, required_lora_digest="loraB:2:0.5")
        assert lat is None
        lat, _, _, prompt, _ = store.semantic_search(emb(1.0), threshold=0.5, required_lora_digest="loraA:1:0.5")
        assert prompt == "a"


class TestTieredReadNonRetention:
    def test_get_demotes_recovered_final(self, tmp_path):
        engine = FakeLMCache()
        store = DiTCacheStore(
            max_entries=10,
            max_memory_gb=1.0,
            lmcache_engine=engine,
            final_disk_dir=str(tmp_path),
        )
        key = make_key(prompt="x")
        store.put(key, torch.full((2, 2), 7.0))
        store.close()  # Drain tier writes before simulating eviction.

        entry = store._store[key.to_hash()]
        entry.latents = None  # simulate eviction to shell

        out = store.get(key)
        assert out is not None and torch.equal(out, torch.full((2, 2), 7.0))
        # must NOT stay resident in tiered mode
        assert entry.latents is None

    def test_get_step_latents_demotes_recovered_steps(self):
        engine = FakeLMCache()
        store = DiTCacheStore(max_entries=10, max_memory_gb=1.0, lmcache_engine=engine)
        steps = [StepLatentData(step_index=0, timestep=40.0, latent=torch.ones(2, 2))]
        key = make_key(prompt="vid")
        store.put(key, torch.zeros(2, 2), step_latents=steps)
        store.close()
        entry = store._store[key.to_hash()]
        entry.step_latents = None

        recovered = store.get_step_latents(key)
        assert recovered is not None and len(recovered) == 1
        assert entry.step_latents is None  # demoted after recovery


class TestBoundedSimilarityStats:
    def test_stats_bounded(self):
        from vllm_omni.diffusion.cache.inter_request.cache_store import _SIM_STATS_MAX_SAMPLES

        store = DiTCacheStore(max_entries=10, max_memory_gb=1.0)
        store._all_sims.extend([0.5] * (_SIM_STATS_MAX_SAMPLES + 5000))
        assert len(store._all_sims) == _SIM_STATS_MAX_SAMPLES
        stats = store.get_similarity_stats()
        assert stats["final_sim"]["total_comparisons"] == _SIM_STATS_MAX_SAMPLES


class TestTierWriteConcurrency:
    def test_blocked_write_allows_reads_and_skips_saturated_queue(self, tmp_path):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        started, resume = Event(), Event()

        class SlowCache(FakeLMCache):
            def put(self, key, tensor):
                started.set()
                assert resume.wait(10), "tier writer was never released"
                return super().put(key, tensor)

        store = DiTCacheStore(max_memory_gb=0, lmcache_engine=SlowCache(), final_disk_dir=str(tmp_path))
        keys = [make_key(prompt=f"generation-{i}") for i in range(3)]
        steps = [StepLatentData(0, 1.0, torch.ones(1))]
        try:
            store.put(keys[0], torch.zeros(1), steps)
            assert started.wait(3)
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    assert pool.submit(store.get, keys[0]).result(timeout=2) is None
                    for key in keys[1:]:
                        pool.submit(store.put, key, torch.ones(1), steps).result(timeout=2)
                finally:
                    resume.set()
        finally:
            resume.set()
            store.close()
        assert store.get(keys[0]).item() == 0
        assert store.get(keys[1]).item() == 1
        assert store.get(keys[2]) is None

    def test_failed_overwrite_does_not_expose_old_or_partial_tier(self, tmp_path):
        class RejectNewMeta(FakeLMCache):
            fail = False

            def put(self, key, tensor):
                if self.fail and key.endswith(":steps_meta"):
                    return False
                return super().put(key, tensor)

        engine = RejectNewMeta()
        store = DiTCacheStore(max_memory_gb=0, lmcache_engine=engine, final_disk_dir=str(tmp_path))
        key = make_key()
        store.put(key, torch.ones(1), [StepLatentData(0, 1, torch.ones(1))])
        store._tier_writer.submit(lambda: None).result(timeout=3)
        assert store.get(key).item() == 1
        engine.fail = True
        store.put(key, torch.zeros(1), [StepLatentData(0, 1, torch.zeros(1))])
        store.close()
        assert store.get(key) is None
        assert store.get_step_latents(key) is None
        assert not list(tmp_path.glob("*.pt"))

    def test_final_disk_budget(self, tmp_path):
        budget = 10 * 1024
        store = DiTCacheStore(
            max_final_disk_gb=budget / 1024**3, lmcache_engine=FakeLMCache(), final_disk_dir=str(tmp_path)
        )
        latent = torch.ones(1024, dtype=torch.float32)
        try:
            for prompt in ("a", "b"):
                store.put(make_key(prompt), latent)
                store._tier_writer.submit(lambda: None).result(timeout=3)
                files = list(tmp_path.glob("*.pt"))
                assert len(files) == 1
                assert files[0].stat().st_size <= budget
            store.clear()
            replacement = make_key("replacement")
            store.put(replacement, latent)
            store._tier_writer.submit(lambda: None).result(timeout=3)
            assert (tmp_path / f"{replacement.to_hash()}.pt").is_file()
            huge = make_key("huge")
            store.put(huge, torch.ones(4096, dtype=torch.float32))
        finally:
            store.close()
        assert not (tmp_path / f"{huge.to_hash()}.pt").exists()
        assert store.get(huge) is not None

    def test_eviction_and_clear_remove_final_files(self, tmp_path):
        store = DiTCacheStore(max_entries=2, lmcache_engine=FakeLMCache(), final_disk_dir=str(tmp_path))
        keys = [make_key(prompt) for prompt in ("a", "b", "c")]
        try:
            for key in keys:
                store.put(key, torch.ones(4))
                store._tier_writer.submit(lambda: None).result(timeout=3)
            assert {p.stem for p in tmp_path.glob("*.pt")} == {k.to_hash() for k in keys[1:]}
            store.clear()
            assert not list(tmp_path.glob("*.pt"))
        finally:
            store.close()

    @pytest.mark.parametrize("action", ["clear", "evict", "replace"])
    def test_discard_during_final_write(self, tmp_path, monkeypatch, action):
        import threading

        from vllm_omni.diffusion.cache.inter_request import cache_store

        entered, resume = threading.Event(), threading.Event()
        save = cache_store._atomic_tensor_save

        def slow_save(tensor, path, **kwargs):
            entered.set()
            assert resume.wait(5)
            return save(tensor, path, **kwargs)

        monkeypatch.setattr(cache_store, "_atomic_tensor_save", slow_save)
        store = DiTCacheStore(
            max_entries=1, max_memory_gb=0, lmcache_engine=FakeLMCache(), final_disk_dir=str(tmp_path)
        )
        key = make_key()
        try:
            store.put(key, torch.ones(1))
            assert entered.wait(3)
            if action == "evict":
                store.put(make_key("other"), torch.zeros(1))
            else:
                store.clear()
                if action == "replace":
                    store.put(key, torch.full((1,), 2))
            assert store.get(key) is None
        finally:
            resume.set()
            store.close()
        if action == "replace":
            assert store.get(key).item() == 2
        else:
            assert not (tmp_path / f"{key.to_hash()}.pt").exists()

    def test_corrupt_disk_file_is_a_miss(self, tmp_path):
        store = DiTCacheStore(max_memory_gb=0, lmcache_engine=FakeLMCache(), final_disk_dir=str(tmp_path))
        key = make_key()
        store.put(key, torch.ones(1))
        store.close()
        (tmp_path / f"{key.to_hash()}.pt").write_bytes(b"truncated tensor")
        assert store.get(key) is None

    def test_interrupted_save_preserves_complete_snapshot(self, tmp_path, monkeypatch):
        store = DiTCacheStore()
        key = make_key()
        store.put(key, torch.ones(1))
        assert store.save_to_disk(tmp_path) == 1
        store.put(key, torch.zeros(1))

        def broken_save(value, path):
            path.write_bytes(b"partial")
            raise OSError("simulated write interruption")

        monkeypatch.setattr(torch, "save", broken_save)
        assert store.save_to_disk(tmp_path) == 0
        reopened = DiTCacheStore()
        assert reopened.load_from_disk(tmp_path) == 1
        assert reopened.get(key).item() == 1
        assert len(list(tmp_path.iterdir())) == 1

    def test_disk_only_step_recovery_releases_borrowed_buffers(self):
        from unittest.mock import Mock

        class DiskOnly(FakeLMCache):
            def __init__(self):
                super().__init__()
                self._storage_manager = SimpleNamespace(get=self.read_disk)
                self.releases = []

            def _make_cache_key(self, key):
                return key

            def get(self, key, device="cpu"):
                return None

            def read_disk(self, key, location):
                assert location == "LocalDiskBackend"
                buffer = self.data[key].clone()
                release = Mock(side_effect=buffer.zero_)
                self.releases.append(release)
                return SimpleNamespace(tensor=buffer, ref_count_down=release)

        engine = DiskOnly()
        store = DiTCacheStore(max_memory_gb=0, lmcache_engine=engine)
        key = make_key()
        store.put(key, torch.ones(1), [StepLatentData(0, 9.0, torch.full((1,), 7))])
        store.close()
        steps = store.get_step_latents(key)
        assert steps and steps[0].timestep == 9.0 and steps[0].latent.item() == 7
        assert len(engine.releases) == 2
        for release in engine.releases:
            release.assert_called_once_with()
