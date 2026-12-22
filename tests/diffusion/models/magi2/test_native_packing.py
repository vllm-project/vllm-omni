# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from vllm_omni.diffusion.models.magi2 import parallel, preview_data_proxy
from vllm_omni.diffusion.models.magi2.configuration_magi2 import (
    Magi2MHCConfig,
    Magi2MoEConfig,
    Magi2PreviewConfig,
)
from vllm_omni.diffusion.models.magi2.layers import Magi2MultiHeadMoE, MultiModalityRMSNorm
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.diffusion.models.magi2.preview_data_proxy import (
    Magi2DataProxy,
    Magi2PreviewDataProxyConfig,
    Modality,
    ModelInput,
)
from vllm_omni.diffusion.models.magi2.sampler_magi2 import CFGConfig, Magi2PreviewSampler

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _tiny_config(params_dtype: torch.dtype = torch.float32, *, moe_layers: int = 1) -> Magi2PreviewConfig:
    # The leading layers are multimodal with MoE, the rest single-modality
    # dense, so every layer belongs to one of two kinds.
    moe_indices = tuple(range(moe_layers))
    return Magi2PreviewConfig(
        num_layers=2 * moe_layers,
        hidden_size=16,
        head_dim=8,
        num_query_groups=2,
        video_in_channels=4,
        audio_in_channels=4,
        text_in_channels=4,
        intermediate_factor=2,
        multimodal_layers=moe_indices,
        params_dtype=params_dtype,
        mhc=Magi2MHCConfig(num_streams=2),
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=8,
            shared_expert_intermediate_size=8,
            modality_shared_expert_intermediate_size=8,
            layers=moe_indices,
        ),
    )


def _tiny_model(
    seed: int = 11,
    params_dtype: torch.dtype = torch.float32,
    *,
    moe_layers: int = 1,
) -> Magi2PreviewTransformer:
    model = Magi2PreviewTransformer(_tiny_config(params_dtype, moe_layers=moe_layers))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype) * 0.02)
        for module in model.modules():
            if isinstance(module, MultiModalityRMSNorm):
                module.weight.zero_()
            elif isinstance(module, Magi2MultiHeadMoE):
                module.router.expert_bias.zero_()
                module.router.expert_bias_ema.zero_()
    return model


def _tiny_sampler(model: torch.nn.Module) -> Magi2PreviewSampler:
    return Magi2PreviewSampler(model, Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=8)))


def _sampler_tensors(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "latent": torch.randn(1, 4, 2, 1, 3, generator=generator),
        "audio_latent": torch.randn(1, 5, 4, generator=generator),
        "txt_feat": torch.randn(1, 3, 4, generator=generator),
        "null_txt_feat": torch.randn(1, 2, 4, generator=generator),
    }


def _longer_text_tensors(seed: int) -> dict[str, torch.Tensor]:
    tensors = _sampler_tensors(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed + 100)
    tensors["txt_feat"] = torch.randn(1, 4, 4, generator=generator)
    return tensors


def test_prepare_model_input_keeps_lengths_on_host() -> None:
    sampler = Magi2PreviewSampler(torch.nn.Identity())
    model_input = sampler.prepare_model_input(**_sampler_tensors(0), t=torch.tensor([500.0]), cfg_config=CFGConfig())

    assert model_input.audio_feat_len == [5, 5]
    assert model_input.txt_feat_len == [3, 2]
    assert model_input.ref_audio_feat_len == [0, 0]
    assert model_input.ref_video_feat_len == [0, 0]

    positive, negative = Magi2PreviewSampler._split_cfg_model_input(model_input)
    assert positive.txt_feat_len == [3]
    assert negative.txt_feat_len == [2]


def test_pre_adapter_embeds_directly_in_checkpoint_dtype() -> None:
    model = _tiny_model(params_dtype=torch.bfloat16)
    packed = torch.randn(6, 4)
    indices = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([4, 5])

    with torch.no_grad():
        hidden = model.pre_adapter(packed, *indices)

    assert hidden.dtype == torch.bfloat16
    assert hidden.shape == (6, model.config.virtual_width)


def test_packed_input_rejects_inconsistent_lengths() -> None:
    model = _tiny_model()
    sampler = _tiny_sampler(model)
    data = sampler.prepare_model_input(**_sampler_tensors(0), t=torch.tensor([500.0]), cfg_config=CFGConfig())
    layout, coords, modalities, varlen, times = sampler.data_proxy.process_input(data).model_args

    with pytest.raises(ValueError, match="features and metadata must share a sequence length"):
        model(layout, coords[:-1], modalities[:-1], varlen, times[:-1])

    layout[0].audio_x_t = layout[0].audio_x_t[:-1]
    with pytest.raises(ValueError, match="token lengths do not match the feature rows"):
        model(layout, coords, modalities, varlen, times)


@pytest.mark.parametrize("world_size", [1, 4, 8])
@pytest.mark.parametrize("num_images", [0, 1, 2])
@pytest.mark.parametrize("add_time_token", [False, True])
@torch.no_grad()
def test_local_features_match_padded_projection(
    world_size: int, num_images: int, add_time_token: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare the dispatched rows and first block input across uneven shards and CFG boundaries."""
    generator = torch.Generator().manual_seed(42)
    data = ModelInput(
        x_t=torch.randn(2, 2, 1, 1, 6, dtype=torch.bfloat16, generator=generator),
        audio_x_t=torch.randn(2, 2, 3, generator=generator),
        audio_feat_len=[1, 2],
        txt_feat=torch.randn(2, 3, 4, generator=generator),
        txt_feat_len=[1, 2],
        t=torch.tensor([0.5, 0.75]),
        per_token_video_t=torch.rand(2, 1, 1, 1, 6, generator=generator),
        per_token_audio_t=torch.rand(2, 2, 1, generator=generator),
    )
    if num_images:
        data.ref_image_feat = torch.randn(2, num_images, 2, 1, 1, 2, generator=generator)
        data.ref_image_feat_len = torch.tensor([[[1, 2], [1, 1]], [[1, 1], [1, 2]]])[:, :num_images]
        data.ref_image_special_token_embedding = torch.randn(2, num_images, 4, generator=generator)
    proxy = Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=2, add_time_token=add_time_token))
    reference = proxy.process_input(data).token_sequence
    monkeypatch.setattr(preview_data_proxy, "_pad_cat", lambda *_: pytest.fail("unexpected padding"))
    packed = proxy.process_input(data)
    layout, coords, modalities, varlen, times = packed.model_args
    assert layout is packed.output_layout
    config = replace(_tiny_config(torch.bfloat16), video_in_channels=2, audio_in_channels=3)
    model = Magi2PreviewTransformer(config)
    monkeypatch.setattr(model.block, "forward", lambda hidden, *_: hidden)
    monkeypatch.setattr(model.post_adapter, "forward", lambda hidden, *_: hidden)
    monkeypatch.setattr(parallel, "gather_sequence", lambda hidden, *_: hidden)
    start = 0
    for rank, size in enumerate(parallel.balanced_split_sizes(len(reference), world_size)):
        group = parallel.Magi2ParallelGroup(None, world_size, rank)
        monkeypatch.setattr(parallel, "get_magi2_ulysses_group", lambda group=group: group)
        local = layout.local_tokens(start, size)
        padded = reference[start : start + size]
        mapping = modalities[start : start + size]
        mapping = torch.where(mapping == Modality.TIME, int(Modality.TEXT), mapping)
        indices = [(mapping == i).nonzero().flatten() for i in range(3)]
        for i, rows in enumerate(indices):
            if rows.numel():
                torch.testing.assert_close(local[i], padded[rows, : 2 + i], rtol=0, atol=0)
            else:
                assert i not in local
        expected = model(reference, coords, modalities, varlen, times)
        torch.testing.assert_close(model(*packed.model_args), expected, rtol=0, atol=0)
        start += size
