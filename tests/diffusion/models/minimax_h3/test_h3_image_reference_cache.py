# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.models.minimax_h3 import image_reference_cache as ref
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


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


def test_shared_storage_charged_once():
    merged, level = torch.ones((2, 4, 8)).unbind()
    entry = ref.ImageReference(torch.ones(2), torch.ones(3), (merged, [level]))
    assert entry.nbytes == (2 + 3 + 64) * 4


def test_hit_does_not_reuse_the_prompt_or_noise(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3

    model = object.__new__(h3.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.tokenizer = object()
    model._reference_cache = ref.ReferenceCache(1024**2)
    image = Image.new("RGB", (1024, 1024))
    request = SimpleNamespace(
        prompts=[{}], is_dummy_run=lambda: False, sampling_params=SimpleNamespace(lora_request=None)
    )
    state = dict(canvas=(64, 64), references=[image], generator_device="cpu", seed=1, prompt="p", steps=6)
    model._parse_request = lambda req: state
    model.vae = SimpleNamespace(
        sample_image_moments=MiniMaxH3ImageVAE.sample_image_moments, normalize_latent=lambda x: x
    )
    monkeypatch.setattr(ref.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(h3, "_dit_cpu_rank_world", lambda: (None, 0, 4))
    monkeypatch.setattr(h3, "check_request_cancellation", lambda: None)
    monkeypatch.setattr(
        h3,
        "minimax_h3_image_presentation",
        lambda tokenizer, *, prompt, image_token_counts: (torch.tensor([ord(prompt)]), torch.tensor([1]), 1),
    )
    computes = []
    samples = []

    def compute(prompt, original, bounded):
        computes.append(prompt)
        entry = ref.ImageReference(torch.zeros(1, 48, 1, 64, 64), torch.tensor([[1, 2, 2]]), (torch.zeros(1, 8), []))
        return entry, (torch.tensor([ord(prompt)]), torch.tensor([1]), 1, {})

    model._compute_reference = compute

    class StopBeforeDenoiseError(Exception):
        pass

    def encode(prompt, refs, *, prepared, reference):
        assert prepared[0].item() == ord(prompt)
        raise StopBeforeDenoiseError

    model._encode_text = encode

    def capture(latent, grid):
        samples.append(latent)
        return torch.zeros(1024, 96)

    model._reference_rows = capture
    for seed, prompt, salt in [(1, "p", "u"), (2, "q", "u"), (1, "r", "u"), (1, "s", "v")]:
        state.update(seed=seed, prompt=prompt)
        request.prompts[0]["cache_salt"] = salt
        with pytest.raises(StopBeforeDenoiseError):
            model.forward(request)
    assert computes == ["p", "s"]
    assert not torch.equal(samples[0], samples[1])
    assert torch.equal(samples[0], samples[2])


@pytest.mark.parametrize("mode", ["disabled", "dummy", "adapter", "multiple", "text"])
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
