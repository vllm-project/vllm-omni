# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for the HunyuanImage3 VAE generator seeding path (issue #9362).

Independent requests must each start their own RNG stream, even with the
same seed. References within a request must advance that request's stream
in order, including when some earlier references are already cached.

The tests extract the production methods verbatim from the checkout sources
(``_parse_and_validate_image_input``, ``_vae_encode``, ``embed_multimodal``,
and the real ``DiagonalGaussianDistribution`` posterior sampling) so CI runs
against the actual code under fix. Everything runs on CPU with synthetic
network stubs: no GPU, no model weights, no vLLM installation.

Invariants enforced here:

- mixed-seed batches, reversed ordering, and same-seed independent requests
  match their standalone latents and embeddings;
- a cache-miss subset (one request omitted) matches the standalone latents;
- a single-image request samples with its own seed through a fresh generator
  (reference-equal latent), i.e. single-image behavior is unchanged;
- unseeded requests still encode without a generator.
"""

import ast
import logging
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers.utils.torch_utils import randn_tensor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MODEL_FILE = _REPO_ROOT / "vllm_omni" / "model_executor" / "models" / "hunyuan_image3" / "hunyuan_image3.py"
_VAE_FILE = _REPO_ROOT / "vllm_omni" / "model_executor" / "models" / "hunyuan_image3" / "autoencoder_kl_3d.py"


def _compile_members(source: str, filename: str, names: set[str], namespace: dict, class_name: str | None = None):
    """Exec the named members of ``source`` (optionally of one class) into ``namespace``.

    ``from __future__ import annotations`` is prepended so unbound annotation
    names never evaluate. A missing member means the source layout drifted and
    this regression test must be updated, so it raises instead of skipping.
    """
    tree = ast.parse(source, filename=filename)
    body = tree.body
    if class_name is not None:
        body = next(node for node in body if isinstance(node, ast.ClassDef) and node.name == class_name).body
    nodes = [node for node in body if getattr(node, "name", None) in names]
    found = {node.name for node in nodes}
    if found != names:
        raise RuntimeError(
            f"Source layout changed in {filename}: missing {sorted(names - found)}; "
            "update tests/model_executor/models/hunyuan_image3/test_vae_generator_seed_batching.py"
        )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, filename, "exec"), namespace)


def _load_production_namespace() -> dict:
    """Namespace with the production methods and the real posterior sampler."""
    namespace: dict = {
        "torch": torch,
        "np": np,
        "randn_tensor": randn_tensor,
        "logger": logging.getLogger("hunyuan_image3.vae_seed_regression"),
        # The TensorSchema wrapper is pass-through for the dict it carries; a
        # plain dict keeps the extracted methods runnable without vLLM.
        "HunyuanImage3PixelInputs": dict,
    }
    _compile_members(
        _MODEL_FILE.read_text(encoding="utf-8"),
        str(_MODEL_FILE),
        {"_parse_and_validate_image_input", "_vae_encode", "embed_multimodal"},
        namespace,
        class_name="HunyuanImage3ForConditionalGeneration",
    )
    _compile_members(
        _VAE_FILE.read_text(encoding="utf-8"),
        str(_VAE_FILE),
        {"DiagonalGaussianDistribution"},
        namespace,
    )
    return namespace


_NS = _load_production_namespace()
DiagonalGaussianDistribution = _NS["DiagonalGaussianDistribution"]


class _TinyVAE:
    """Records the generator actually used for each posterior sample."""

    dtype = torch.float32
    config = SimpleNamespace()

    def __init__(self, records: list[dict]):
        self.records = records

    def encode(self, images: torch.Tensor):
        # Real posterior shape math, synthetic parameters: mean=pixels, std=1.
        mean = images[:, :1].unsqueeze(2)
        posterior = DiagonalGaussianDistribution(torch.cat((mean, torch.zeros_like(mean)), dim=1))

        def sample(generator=None):
            latent = posterior.sample(generator)
            self.records.append(
                {
                    "used_seed": None if generator is None else generator.initial_seed(),
                    "latent": latent.detach().clone(),
                }
            )
            return latent

        return SimpleNamespace(latent_dist=SimpleNamespace(mean=mean, sample=sample))


class _TinyHunyuanModel:
    """Binds the extracted production methods to deterministic stubs."""

    _parse_and_validate_image_input = _NS["_parse_and_validate_image_input"]
    _vae_encode = _NS["_vae_encode"]
    embed_multimodal = _NS["embed_multimodal"]
    _mrope_joint_img_sep_token_id = 0

    def __init__(self):
        self.records: list[dict] = []
        self.config = SimpleNamespace(vae_downsample_factor=(1, 1), patch_size=1)
        self.vae = _TinyVAE(self.records)
        self.model = SimpleNamespace(embed_input_ids=lambda ids: torch.zeros((len(ids), 2)))

    def _vit_encode(self, pixel_values, attention_mask, spatial_shapes):
        return torch.zeros((len(pixel_values), 1, 2))

    def time_embed(self, timestep):
        return torch.zeros((1, 2))

    def patch_embed(self, latent, time_embedding):
        return latent.reshape(1, -1, 2), None, None


# Each entry is one independent single-image request: distinct synthetic pixels
# and its own vae_generator_seed, exactly what the processor's
# MultiModalFieldConfig.batched("image") grouping hands to embed_multimodal.
_REQUESTS = {
    "A": {"marker": 1.0, "seed": 42},
    "B": {"marker": 2.0, "seed": 123},
    "C": {"marker": 3.0, "seed": 42},
    "U": {"marker": 5.0, "seed": None},
}


def _request_kwargs(label: str) -> dict:
    """Kwargs payload for one grouped single-image request item."""
    request = _REQUESTS[label]
    kwargs = {
        "vit_pixel_values": torch.full((1, 1, 2), request["marker"]),
        "vit_pixel_attention_mask": torch.ones((1, 1), dtype=torch.bool),
        "vit_spatial_shapes": torch.tensor([[1, 1]]),
        "vae_pixel_values": torch.full((12,), request["marker"]),
        "vae_pixel_size": torch.tensor([12]),
        "vae_token_grid_hw": torch.tensor([[2, 2]]),
    }
    if request["seed"] is not None:
        kwargs["vae_generator_seed"] = torch.tensor([request["seed"]], dtype=torch.long)
        kwargs["vae_rng_prefix_grids"] = torch.empty((1, 0, 2), dtype=torch.long)
    return kwargs


def _batch_requests(labels: list[str]):
    # vLLM v0.32.0 splits consecutive items with different field sets:
    # https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/multimodal/utils.py#L168-L189
    for keys, group in groupby((_request_kwargs(label) for label in labels), key=lambda kw: kw.keys()):
        items = list(group)
        yield {key: torch.cat([item[key] for item in items]) for key in keys}


def _run(labels: list[str]) -> list[dict]:
    """Run the encoder batches and return per-request latent records."""
    model = _TinyHunyuanModel()
    outputs = [output for batch in _batch_requests(labels) for output in model.embed_multimodal(**batch)]
    assert len(outputs) == len(labels), f"expected {len(labels)} embeddings, got {len(outputs)}"
    assert len(model.records) == len(labels), f"expected {len(labels)} VAE samples, got {len(model.records)}"
    results = []
    for label, record, output in zip(labels, model.records, outputs, strict=True):
        assert record["latent"].shape == (1, 1, 1, 2, 2)
        assert output.shape == (4, 2)
        results.append(
            {
                "label": label,
                "seed": _REQUESTS[label]["seed"],
                "used_seed": record["used_seed"],
                "latent": record["latent"],
                "embedding": output.detach().clone(),
            }
        )
    return results


def _assert_matches_standalone(observed: dict, standalone: dict) -> None:
    assert observed["used_seed"] == standalone["used_seed"], (
        f"{observed['label']}: generator seed {observed['used_seed']} does not match "
        f"standalone seed {standalone['used_seed']}"
    )
    max_diff = (observed["latent"] - standalone["latent"]).abs().max().item()
    assert torch.equal(observed["latent"], standalone["latent"]), (
        f"{observed['label']}: latent depends on batch composition (max_abs_diff={max_diff})"
    )
    assert torch.equal(observed["embedding"], standalone["embedding"]), (
        f"{observed['label']}: embedding depends on batch composition"
    )


def test_single_image_uses_fresh_generator_with_request_seed():
    """Single-image behavior: the latent is the reference posterior sample of a
    fresh generator seeded with the request's own seed."""
    for label in ("A", "B"):
        seed = _REQUESTS[label]["seed"]
        [observed] = _run([label])

        vae_image = torch.full((1, 3, 2, 2), _REQUESTS[label]["marker"])
        mean = vae_image[:, :1].unsqueeze(2)
        posterior = DiagonalGaussianDistribution(torch.cat((mean, torch.zeros_like(mean)), dim=1))
        reference = posterior.sample(torch.Generator(device="cpu").manual_seed(seed))

        assert observed["used_seed"] == seed, f"{label}: used seed {observed['used_seed']} != request seed {seed}"
        assert torch.equal(observed["latent"], reference), f"{label}: latent is not the seed-{seed} reference sample"


def test_mixed_seed_batch_matches_standalone():
    standalone = {r["label"]: r for r in (_run(["A"])[0], _run(["B"])[0])}
    for observed, expected in zip(_run(["A", "B"]), standalone.values(), strict=True):
        _assert_matches_standalone(observed, expected)


def test_reversed_order_batch_matches_standalone():
    standalone = {r["label"]: r for r in (_run(["B"])[0], _run(["A"])[0])}
    for observed, expected in zip(_run(["B", "A"]), standalone.values(), strict=True):
        _assert_matches_standalone(observed, expected)


def test_independent_same_seed_requests_match_standalone():
    """Two different images with the same seed must not share one RNG stream."""
    standalone = {r["label"]: r for r in (_run(["A"])[0], _run(["C"])[0])}
    for observed, expected in zip(_run(["A", "C"]), standalone.values(), strict=True):
        _assert_matches_standalone(observed, expected)


def test_three_image_batch_matches_standalone():
    labels = ["A", "B", "C"]
    standalone = {r["label"]: r for r in (_run([label])[0] for label in labels)}
    for observed, expected in zip(_run(labels), standalone.values(), strict=True):
        _assert_matches_standalone(observed, expected)


def test_batch_subset_matches_standalone():
    """A cache-miss subset (one request omitted) must not change the rest."""
    standalone = {r["label"]: r for r in (_run(["B"])[0], _run(["C"])[0])}
    for observed, expected in zip(_run(["B", "C"]), standalone.values(), strict=True):
        _assert_matches_standalone(observed, expected)


@pytest.mark.parametrize("seeds", [torch.tensor([42]), torch.tensor([42, 123, 456])])
def test_seed_count_must_match_image_count(seeds: torch.Tensor):
    [kwargs] = _batch_requests(["A", "B"])
    kwargs["vae_generator_seed"] = seeds

    model = _TinyHunyuanModel()
    with pytest.raises(
        ValueError,
        match=rf"Number of VAE generator seeds \({seeds.numel()}\) does not match number of VAE images \(2\)",
    ):
        model.embed_multimodal(**kwargs)


def test_unseeded_requests_run_without_generator():
    [single] = _run(["U"])
    assert single["used_seed"] is None

    pair = _run(["U", "U"])
    assert len(pair) == 2
    assert all(record["used_seed"] is None for record in pair)


def test_seeded_and_unseeded_requests_use_separate_batches():
    [seeded, unseeded] = _run(["A", "U"])
    _assert_matches_standalone(seeded, _run(["A"])[0])
    assert unseeded["used_seed"] is None


@pytest.mark.parametrize("only_second_reference", [False, True], ids=["full-request", "cache-hit"])
@pytest.mark.parametrize("first_grid", [(2, 2), (3, 6)], ids=["identical-reference", "different-resolution"])
def test_same_request_references_advance_rng(only_second_reference: bool, first_grid: tuple[int, int]):
    labels = ["A"] if only_second_reference else ["A", "A"]
    [kwargs] = _batch_requests(labels)
    prefix = torch.tensor([first_grid])
    if only_second_reference:
        kwargs["vae_rng_prefix_grids"] = prefix.unsqueeze(0)
    else:
        kwargs["vae_rng_prefix_grids"] = [prefix[:0], prefix]
        kwargs["vae_token_grid_hw"][0] = prefix[0]
        first_size = 3 * first_grid[0] * first_grid[1]
        kwargs["vae_pixel_values"] = torch.ones(first_size + 12)
        kwargs["vae_pixel_size"][0] = first_size
    model = _TinyHunyuanModel()
    model.embed_multimodal(**kwargs)

    generator = torch.Generator().manual_seed(42)
    expected = []
    for height, width in (first_grid, (2, 2)):
        mean = torch.ones((1, 1, 1, height, width))
        posterior = DiagonalGaussianDistribution(torch.cat((mean, torch.zeros_like(mean)), dim=1))
        expected.append(posterior.sample(generator))
    if only_second_reference:
        expected = expected[1:]
    for record, latent in zip(model.records, expected, strict=True):
        assert torch.equal(record["latent"], latent)


def test_new_request_with_same_seed_restarts_after_multi_reference_request():
    [kwargs] = _batch_requests(["A", "A", "A"])
    empty = torch.empty((0, 2), dtype=torch.long)
    kwargs["vae_rng_prefix_grids"] = [empty, torch.tensor([[2, 2]]), empty]
    model = _TinyHunyuanModel()
    model.embed_multimodal(**kwargs)
    first, second, standalone = [record["latent"] for record in model.records]
    assert not torch.equal(first, second)
    assert torch.equal(first, standalone)


class _ImageProcessor:
    def __call__(self, prompt, images, **kwargs):
        return {"vae_token_grid_hw": torch.tensor([(height, width) for width, height in images])}


class _CacheHasher:
    @staticmethod
    def hash_kwargs(algorithm, *, image, vae_rng_prefix):
        return sha256(f"{image}:{vae_rng_prefix}".encode()).hexdigest()


@dataclass
class _Field:
    data: torch.Tensor


@dataclass
class _PromptDetails:
    vae_token_grid_hw: tuple[int, int]


class _SenderCache:
    def __init__(self, cached_update, cached_payload):
        self.cached_update = cached_update
        self.cached_payload = cached_payload
        self.touched = []
        self.lookups = []

    def touch_sender_cache_item(self, image_hash):
        self.touched.append(image_hash)

    def get_and_update_item(self, item, image_hash):
        assert self.touched == ["cached", "miss"]
        self.lookups.append(image_hash)
        if image_hash == "cached":
            assert item is None
            return self.cached_payload, [self.cached_update]
        assert item is not None
        return item


@pytest.fixture
def processor_methods():
    namespace = {
        "torch": torch,
        "logger": logging.getLogger(__name__),
        "replace": replace,
        "HunyuanImage3PromptUpdateDetails": _PromptDetails,
        "MultiModalKwargsItem": dict,
        "MultiModalKwargsItems": dict,
        "MultiModalHasher": _CacheHasher,
        "super": lambda: SimpleNamespace(_get_mm_hashes=lambda inputs: {"image": list(inputs.image_hashes)}),
    }
    _compile_members(
        _MODEL_FILE.read_text(encoding="utf-8"),
        str(_MODEL_FILE),
        {"_get_mm_hashes", "_merge_mm_kwargs", "_call_hf_processor"},
        namespace,
        class_name="HunyuanImage3MultiModalProcessor",
    )
    info = SimpleNamespace(
        get_image_processor=lambda **kwargs: _ImageProcessor(),
        ctx=SimpleNamespace(get_mm_config=lambda: SimpleNamespace(mm_hasher_algorithm="sha256")),
    )
    return SimpleNamespace(
        info=info,
        _recompute_cached_prompt_update=lambda update, index: SimpleNamespace(content=update.content, item_idx=index),
    ), namespace


@pytest.mark.parametrize("cached_payload", [None, {"address": object()}], ids=["sender-lru", "shared-memory"])
def test_processor_keeps_rng_prefix_for_uuid_only_cache_hit(processor_methods, cached_payload):
    processor, methods = processor_methods
    processor_kwargs = {"vae_generator_seed": 42}
    process = methods["_call_hf_processor"]
    full = process(processor, "", {"images": [(6, 3), (2, 2)]}, processor_kwargs, {})
    missing = process(processor, "", {"images": [(2, 2)]}, processor_kwargs, {})
    cache = _SenderCache(SimpleNamespace(content=_PromptDetails((3, 6))), cached_payload)
    [miss_prefix] = missing["vae_rng_prefix_grids"]
    payload = {"vae_rng_prefix_grids": _Field(miss_prefix)}
    kwargs, updates = methods["_merge_mm_kwargs"](
        processor,
        cache,
        {"image": ["cached", "miss"]},
        {"image": [True, False]},
        {"image": [payload]},
        {"image": [[SimpleNamespace(content=_PromptDetails((2, 2)))]]},
    )
    assert full["vae_rng_prefix_grids"][0].shape == (0, 2)
    assert kwargs["image"][0] is cached_payload
    assert torch.equal(kwargs["image"][1]["vae_rng_prefix_grids"].data, full["vae_rng_prefix_grids"][1])
    assert torch.equal(payload["vae_rng_prefix_grids"].data, miss_prefix)
    assert [update.item_idx for [update] in updates["image"]] == [0, 1]
    assert cache.lookups == ["cached", "miss"]

    [encoder_batch] = _batch_requests(["A"])
    encoder_batch["vae_rng_prefix_grids"] = kwargs["image"][1]["vae_rng_prefix_grids"].data.unsqueeze(0)
    model = _TinyHunyuanModel()
    model.embed_multimodal(**encoder_batch)
    generator = torch.Generator().manual_seed(42)
    randn_tensor((1, 1, 1, 3, 6), generator=generator)
    expected = 1 + randn_tensor((1, 1, 1, 2, 2), generator=generator)
    assert torch.equal(model.records[0]["latent"], expected)


def test_repeated_reference_gets_a_distinct_cache_key(processor_methods):
    processor, methods = processor_methods
    inputs = SimpleNamespace(hf_processor_mm_kwargs={"vae_generator_seed": 42}, image_hashes=["A", "A"])
    full = methods["_get_mm_hashes"](processor, inputs)["image"]
    inputs.image_hashes = ["A"]
    standalone = methods["_get_mm_hashes"](processor, inputs)["image"]
    assert full[:1] == standalone
    assert full[1] != full[0]
