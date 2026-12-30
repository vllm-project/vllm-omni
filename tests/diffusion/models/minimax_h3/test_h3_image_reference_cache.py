# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import hashlib
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3 import image_reference_cache as ref
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE
from vllm_omni.errors import OmniClientError
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_large_image_key_covers_all_source_pixels():
    image = Image.new("RGB", (1600, 1200))
    image.putpixel((1599, 1199), (1, 2, 3))
    digest = hashlib.sha256(image.width.to_bytes(8, "big") + image.height.to_bytes(8, "big"))
    digest.update(image.tobytes())
    assert ref.image_key(image, None) == digest.digest()


@pytest.mark.cpu
def test_invalid_cache_salt():
    with pytest.raises(OmniClientError, match="cache_salt"):
        ref.image_key(Image.new("RGB", (32, 32)), 123)


@pytest.mark.cpu
def test_cache_eviction_and_partial_miss(monkeypatch):
    im = Image.new("RGB", (32, 64))
    a = ref.image_key(im, None)
    assert a != ref.image_key(im, "session")
    assert a == ref.image_key(im.copy(), None)
    assert a != ref.image_key(Image.new("RGB", (64, 32)), None)
    im.putpixel((3, 2), (1, 2, 3))
    b = ref.image_key(im, None)
    assert a != b
    value = ref.ImageReference(torch.ones(4), torch.ones(3), (torch.ones(8), []))
    c = ref.ReferenceCache(2 * value.nbytes)
    for k in [a, b, b]:
        c.put(k, value)
    monkeypatch.setattr(ref.dist, "all_reduce", lambda *args, **kwargs: None)
    assert c.lookup(a, None) is value
    c.put(b"new", value)
    assert b not in c.entries and c.used == 2 * value.nbytes
    c.put(b"too large", ref.ImageReference(torch.ones(100), torch.ones(3), (torch.ones(8), [])))
    assert len(c.entries) == 2 and b"too large" not in c.entries
    monkeypatch.setattr(ref.dist, "all_reduce", lambda status, **kwargs: status.zero_())
    assert c.lookup(a, None) is None
    c.clear()
    assert not c.entries and c.used == 0


@pytest.mark.cpu
def test_sample_replays_original_rng():
    m = torch.linspace(-40, 30, 192).view(1, 48, 1, 2, 2)
    original = m.clone()
    out = []
    for seed in [42, 43, 42]:
        actual, expected = [torch.Generator().manual_seed(seed) for _ in range(2)]
        for g in (actual, expected):
            torch.randn(7, generator=g)
            torch.randn(113, generator=g)
        sample = MiniMaxH3ImageVAE.sample_image_moments(m, generator=actual)
        mean, logvar = m.chunk(2, dim=1)
        std = logvar.clamp(-30, 20).mul(0.5).exp_()
        want = torch.randn(mean.shape, generator=expected).mul_(std).add_(mean).half().float()
        assert torch.equal(sample, want) and torch.equal(expected.get_state(), actual.get_state())
        assert torch.equal(m, original)
        out.append(sample)
    assert torch.equal(out[0], out[2]) and not torch.equal(out[0], out[1])


@pytest.mark.cpu
def test_text_uses_grid_and_all_deepstack_levels_without_rerunning_vision(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import encoder as qwen

    class Vision(torch.nn.Module):
        config = SimpleNamespace(spatial_merge_size=2)
        deepstack_visual_indexes = (1, 2, 3)
        calls = 0

        def forward(self, values, grid):
            self.calls += 1
            assert tuple(grid[0].tolist()) == (1, 4, 4)
            return values, [values + i for i in range(1, 4)]

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 8)

        def forward(self, inputs, positions, visual_pos_masks, deepstack_visual_embeds):
            self.saved = (
                inputs.clone(),
                positions.clone(),
                visual_pos_masks.clone(),
                *(t.clone() for t in deepstack_visual_embeds),
            )
            return inputs

    monkeypatch.setattr(qwen, "MINIMAX_H3_QWEN3VL_HIDDEN_DIM", 8)
    model = qwen.MiniMaxH3Qwen3VLEncoder("", device=torch.device("cpu"), load_model=False)
    model.vision = Vision()
    model.text_model = Text()
    model.image_token_id = 3
    ids = torch.tensor([1, 3, 3, 3, 3, 2])
    grid = torch.tensor([[1, 4, 4]])
    values = torch.arange(32, dtype=torch.bfloat16).view(4, 8)
    packed = (values, [values + i for i in range(1, 4)])
    original = model.encode_ids(ids, pixel_values=values, image_grid_thw=grid)
    saved = model.text_model.saved
    cached = model.encode_ids(ids, image_features=packed, image_grid_thw=grid)
    assert torch.equal(original, cached) and model.vision.calls == 1
    assert all(torch.equal(x, y) for x, y in zip(saved, model.text_model.saved, strict=True))
    with pytest.raises(ValueError, match="precomputed"):
        model.encode_ids(ids, pixel_values=values, image_features=packed, image_grid_thw=grid)
    with pytest.raises(ValueError, match="DeepStack"):
        model.encode_ids(ids, image_features=(values, []), image_grid_thw=grid)


@pytest.mark.cpu
def test_shared_storage_charged_once():
    merged, level = torch.ones((2, 4, 8)).unbind()
    entry = ref.ImageReference(torch.ones(2), torch.ones(3), (merged, [level]))
    assert entry.nbytes == (2 + 3 + 64) * 4


@pytest.mark.parametrize(
    "generator_device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu),
        pytest.param(
            "npu",
            marks=[
                *hardware_marks(res={"npu": "A3"}, num_cards=1),
                pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires Ascend NPU"),
            ],
        ),
    ],
)
def test_reference_reuse_across_canvases(monkeypatch, generator_device):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3

    model = object.__new__(h3.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.tokenizer = object()
    image = Image.new("RGB", (1024, 1024))
    request = SimpleNamespace(
        prompts=[{}], is_dummy_run=lambda: False, sampling_params=SimpleNamespace(lora_request=None)
    )
    state = dict(references=[image], generator_device=generator_device, steps=6)
    model._parse_request = lambda req: state
    moments = torch.zeros(1, 48, 1, 64, 64)
    model.vae = object.__new__(MiniMaxH3ImageVAE)
    torch.nn.Module.__init__(model.vae)
    model.vae.encode_image_moments = lambda image, group: moments
    model.vae.normalize_latent = lambda x: x
    model._vae_group = None
    monkeypatch.setattr(ref.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(h3, "_dit_cpu_rank_world", lambda: (None, 0, 4))
    monkeypatch.setattr(h3, "check_request_cancellation", lambda: None)
    monkeypatch.setattr(
        h3,
        "minimax_h3_image_presentation",
        lambda tokenizer, *, prompt, image_token_counts: (torch.tensor([ord(prompt)]), torch.tensor([1]), 1),
    )
    computes = []
    rng_states = []
    rows = []

    def compute(prompt, original, bounded):
        computes.append(prompt)
        entry = ref.ImageReference(moments, torch.tensor([[1, 2, 2]]), (torch.zeros(1, 8), []))
        return entry, (torch.tensor([ord(prompt)]), torch.tensor([1]), 1, {})

    def sample(params, *, generator):
        latent = MiniMaxH3ImageVAE.sample_image_moments(params, generator=generator)
        rng_states.append(generator.get_state().clone())
        return latent

    def capture(latent, grid):
        packed = h3.MiniMaxH3ImagePipeline._reference_rows(model, latent, grid)
        rows.append(packed)
        return packed

    class StopBeforeDenoiseError(Exception):
        pass

    def encode(prompt, refs, *, prepared=None, reference=None):
        if model._reference_cache is not None:
            assert prepared[0].item() == ord(prompt)
        raise StopBeforeDenoiseError

    model._compute_reference = compute
    model.vae.sample_image_moments = sample
    model._reference_rows = capture
    model._encode_text = encode
    requests = [
        (64, 1, "p", "u"),
        (96, 1, "q", "u"),
        (64, 1, "r", "u"),
        (64, 2, "s", "u"),
        (64, 1, "t", "v"),
    ]
    for cache in (None, ref.ReferenceCache(1024**2)):
        model._reference_cache = cache
        for width, seed, prompt, salt in requests:
            state.update(canvas=(width, 64), seed=seed, prompt=prompt)
            request.prompts[0]["cache_salt"] = salt
            with pytest.raises(StopBeforeDenoiseError):
                model.forward(request)
    assert computes == ["p", "t"]
    assert torch.equal(rows[0], rows[2]) and not torch.equal(rows[0], rows[3])
    n = len(requests)
    for values in (rows, rng_states):
        assert len(values) == 2 * n
        for off, on in zip(values[:n], values[n:], strict=True):
            assert torch.equal(off, on)


@pytest.mark.parametrize("mode", ["disabled", "dummy", "adapter", "multiple", "text"])
@pytest.mark.cpu
def test_ineligible_requests_keep_original_reference_path(monkeypatch, mode):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3

    model = object.__new__(h3.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model._reference_cache = None if mode == "disabled" else ref.ReferenceCache(1024)
    count = {"multiple": 2, "text": 0}.get(mode, 1)
    images = [Image.new("RGB", (1024, 1024))] * count
    model._parse_request = lambda req: dict(
        canvas=(64, 64), references=images, generator_device="cpu", seed=42, prompt="edit"
    )
    request = SimpleNamespace(
        prompts=[{}],
        is_dummy_run=lambda: mode == "dummy",
        sampling_params=SimpleNamespace(lora_request=mode == "adapter"),
    )
    monkeypatch.setattr(h3, "check_request_cancellation", lambda: None)
    monkeypatch.setattr(h3, "image_key", lambda *args: pytest.fail("unexpected cache lookup"))

    class OriginalPathReachedError(Exception):
        pass

    def original(refs, grids, generator):
        assert refs == images and len(grids) == count
        raise OriginalPathReachedError

    model._encode_references = original
    with pytest.raises(OriginalPathReachedError):
        model.forward(request)


@pytest.mark.cpu
def test_weight_reload_clears_entries_before_loading():
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3

    model = object.__new__(h3.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(model)
    model.vae = torch.nn.Identity()
    model.post_load_weights = lambda: None
    cache = model._reference_cache = ref.ReferenceCache(1024)
    cache.put(b"before", ref.ImageReference(torch.ones(4), torch.ones(3), (torch.ones(8), [])))
    assert cache.used > 0
    model.load_weights([])
    assert cache.used == 0 and not cache.entries
