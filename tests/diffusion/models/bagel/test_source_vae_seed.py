# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from torch import nn

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.models.bagel.autoencoder import DiagonalGaussian, DistributedAutoEncoder
from vllm_omni.diffusion.models.bagel.bagel_transformer import Bagel, get_flattened_position_ids_extrapolate
from vllm_omni.diffusion.models.bagel.pipeline_bagel import BagelPipeline
from vllm_omni.diffusion.models.lance.lance_transformer import LanceBagel
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _SourceLatentReadyError(Exception):
    def __init__(self, latent: torch.Tensor):
        self.latent = latent


def _init_tiny_vae(vae: DistributedAutoEncoder) -> None:
    nn.Module.__init__(vae)
    vae.encoder = Mock(return_value=torch.zeros(1, 4, 8, 8))
    vae.reg = DiagonalGaussian()
    vae.scale_factor = 1.0
    vae.shift_factor = 0.0


class _ProbeVAE(DistributedAutoEncoder):
    def __init__(self):
        _init_tiny_vae(self)

    def is_distributed_enabled(self) -> bool:
        return False

    def encode(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        raise _SourceLatentReadyError(super().encode(images, **kwargs))


@pytest.fixture
def source_pipeline():
    pipeline = object.__new__(BagelPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = Mock(dtype=torch.float32)
    pipeline.vae = _ProbeVAE()
    pipeline.new_token_ids = {"start_of_image": 100, "end_of_image": 101}

    bagel = object.__new__(Bagel)
    nn.Module.__init__(bagel)
    bagel.max_latent_size = 4
    bagel.latent_downsample = 16
    bagel.vit_patch_size = 14
    bagel.vit_max_num_patch_per_side = 70
    bagel.config = Mock()
    bagel.config.llm_config.num_hidden_layers = 1
    bagel.get_flattened_position_ids = get_flattened_position_ids_extrapolate
    pipeline.bagel = bagel
    return pipeline


@pytest.fixture
def encode_source_image(source_pipeline):
    def encode(seed: int | None) -> torch.Tensor:
        prompt = {
            "prompt": "edit",
            "modalities": ["image"],
            "multi_modal_data": {"image": Image.new("RGB", (64, 64))},
        }
        sampling = OmniDiffusionSamplingParams(height=64, width=64, num_inference_steps=2, seed=seed)
        with pytest.raises(_SourceLatentReadyError) as exc:
            source_pipeline._forward_single(prompt, sampling)
        return exc.value.latent

    return encode


@pytest.mark.parametrize("seed", [0, 42])
def test_img2img_source_latent_depends_on_request_seed(encode_source_image, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        first = encode_source_image(seed)
        other = encode_source_image(7)
        torch.randn(32)
        state = torch.random.get_rng_state()
        repeat = encode_source_image(seed)
        assert torch.equal(first, repeat)
        assert not torch.equal(first, other)
        dit_noise = torch.randn(first.shape, generator=torch.Generator().manual_seed(seed))
        assert not torch.equal(first, dit_noise)
        assert torch.equal(torch.random.get_rng_state(), state)


def test_unseeded_img2img_source_latent_remains_stochastic(encode_source_image):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        assert not torch.equal(encode_source_image(None), encode_source_image(None))


def test_lance_prefill_keeps_its_vae_signature(source_pipeline, encode_source_image, monkeypatch):
    class LanceVAE(nn.Module):
        def encode(self, images: torch.Tensor) -> torch.Tensor:
            raise _SourceLatentReadyError(images)

    source_pipeline.vae = LanceVAE()
    monkeypatch.setattr(Bagel, "forward_cache_update_vae", LanceBagel.forward_cache_update_vae)
    assert encode_source_image(42).shape == (1, 3, 64, 64)


def test_tiled_vae_seed_is_independent_of_tile_execution_order(monkeypatch):
    vae = object.__new__(DistributedAutoEncoder)
    _init_tiny_vae(vae)
    monkeypatch.setattr(vae, "is_distributed_enabled", lambda: True)
    order = [0, 1]

    def execute(tensor, operator, *, broadcast_result):
        assert broadcast_result
        results = {i: operator.exec(TileTask(i, (0, i), tensor)) for i in order}
        return torch.stack([results[0], results[1]])

    vae.distributed_executor = Mock(execute=execute)
    images = torch.zeros(1, 3, 64, 64)
    seed = (1 << 64) - 1

    first = vae.encode(images, seed=seed)
    order.reverse()
    repeat = vae.encode(images, seed=seed)

    assert torch.equal(first, repeat)
    assert not torch.equal(first[0], first[1])


@pytest.mark.parametrize("seed", [0, 42, (1 << 64) - 1])
def test_ordered_reference_latents_are_reproducible(source_pipeline, encode_source_image, monkeypatch, seed):
    single = encode_source_image(seed)
    latents = []

    def record_vae(vae, cache, **kwargs):
        with pytest.raises(_SourceLatentReadyError) as exc:
            Bagel.forward_cache_update_vae(source_pipeline.bagel, vae, cache, **kwargs)
        latents.append(exc.value.latent)
        return cache

    def encode(count, request_seed):
        latents.clear()
        images = [Image.new("RGB", (64, 64))] * count
        prompt = {"prompt": "edit", "multi_modal_data": {"image": images}}
        sampling = OmniDiffusionSamplingParams(height=64, width=64, seed=request_seed)
        with pytest.raises(StopIteration):
            source_pipeline._forward_single(prompt, sampling)
        assert len(latents) == count
        return torch.stack(latents)

    monkeypatch.setattr(source_pipeline.bagel, "forward_cache_update_vae", record_vae)
    monkeypatch.setattr(source_pipeline.bagel, "forward_cache_update_vit", lambda cache, **kw: cache)
    monkeypatch.setattr(source_pipeline.bagel, "prepare_prompts", Mock(side_effect=StopIteration))
    source_pipeline.tokenizer = Mock()
    with torch.random.fork_rng(devices=[]):
        first = encode(4, seed)
        assert torch.equal(first[0], single)
        assert len(first.unique(dim=0)) == 4
        torch.randn(32)
        state = torch.random.get_rng_state()
        assert torch.equal(first, encode(4, seed))
        assert torch.equal(first[:2], encode(2, seed))
        assert not torch.equal(first, encode(4, 7))
        assert torch.equal(state, torch.random.get_rng_state())
        assert not torch.equal(encode(2, None), encode(2, None))
