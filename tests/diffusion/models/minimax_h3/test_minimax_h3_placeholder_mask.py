# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

# Ref2VA with one image and a 5-second 768x1344 reference video.
IMAGE_TOKENS = 1008
VIDEO_TOKENS = 5040


@pytest.fixture
def encoder() -> MiniMaxH3Qwen3VLEncoder:
    return MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=False)


@pytest.fixture
def mixed_inputs(encoder: MiniMaxH3Qwen3VLEncoder) -> tuple[torch.Tensor, torch.Tensor]:
    # Each call sees the full sequence even when only one feature tensor is supplied.
    ids = torch.zeros((1, 6639), dtype=torch.long)
    ids[:, 100 : 100 + IMAGE_TOKENS] = encoder.image_token_id
    ids[:, 1200 : 1200 + VIDEO_TOKENS] = encoder.video_token_id
    return ids, torch.empty((1, 6639, 5120), dtype=torch.bfloat16)


@pytest.mark.parametrize(
    ("image", "video"),
    [(True, False), (False, True), (True, True), (False, False)],
    ids=["image-only", "video-only", "both", "neither"],
)
def test_placeholder_mask(
    encoder: MiniMaxH3Qwen3VLEncoder, mixed_inputs: tuple[torch.Tensor, torch.Tensor], image: bool, video: bool
) -> None:
    ids, embeds = mixed_inputs
    image_mask, video_mask = encoder._get_placeholder_mask(
        ids,
        inputs_embeds=embeds,
        image_features=embeds.new_empty((IMAGE_TOKENS, embeds.size(-1))) if image else None,
        video_features=embeds.new_empty((VIDEO_TOKENS, embeds.size(-1))) if video else None,
    )

    for mask, active, token in (
        (image_mask, image, encoder.image_token_id),
        (video_mask, video, encoder.video_token_id),
    ):
        if active:
            assert mask is not None
            assert mask.shape == embeds.shape
            # A zero stride makes one column sufficient to check every hidden channel.
            assert mask.stride() == (*ids.stride(), 0)
            torch.testing.assert_close(mask[..., 0], ids == token)
        else:
            assert mask is None


@pytest.mark.parametrize(("modality", "tokens"), [("Image", IMAGE_TOKENS), ("Video", VIDEO_TOKENS)])
def test_placeholder_count_mismatch(
    encoder: MiniMaxH3Qwen3VLEncoder, mixed_inputs: tuple[torch.Tensor, torch.Tensor], modality: str, tokens: int
) -> None:
    ids, embeds = mixed_inputs
    features = embeds.new_empty((tokens - 1, embeds.size(-1)))
    with pytest.raises(ValueError) as error:
        encoder._get_placeholder_mask(
            ids,
            inputs_embeds=embeds,
            image_features=features if modality == "Image" else None,
            video_features=features if modality == "Video" else None,
        )
    assert str(error.value) == (
        f"{modality} features and {modality.lower()} tokens do not match: tokens: {tokens}, features: {tokens - 1}"
    )
