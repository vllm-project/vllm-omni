# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""P-Image-OSS's encoder captures the same hidden states as HF ``output_hidden_states``."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
from vllm.utils.network_utils import get_file_store_init_method

from vllm_omni.diffusion.models.p_image_oss.text_encoder import PImageOSSQwen3VLEncoder

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_LAYERS = 5
# Two middle layers, the last raw layer and the final normed state, as P reads
# (13, 19, 25, 31, 36) of 36. Index 4 vs 5 checks the norm is applied only last.
_INDICES = (1, 3, 4, _LAYERS)


@pytest.fixture(autouse=True)
def _init_distributed():
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    try:
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method=get_file_store_init_method(), backend="gloo"
        )
        initialize_model_parallel()
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


class _SingleRankGroup:
    rank_in_group = 0
    world_size = 1


def _tiny_config() -> Qwen3VLConfig:
    text_config = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        max_position_embeddings=64,
    )
    vision_config = Qwen3VLVisionConfig(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=4, num_position_embeddings=16, out_hidden_size=32
    )
    return Qwen3VLConfig(text_config=text_config.to_dict(), vision_config=vision_config.to_dict())


def _reference_model(config: Qwen3VLConfig) -> Qwen3VLTextModel:
    torch.manual_seed(0)
    model = Qwen3VLTextModel(config.text_config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.2)
    return model


def _build_encoder(monkeypatch: pytest.MonkeyPatch, config: Qwen3VLConfig) -> PImageOSSQwen3VLEncoder:
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", classmethod(lambda cls, *args, **kwargs: config))
    return PImageOSSQwen3VLEncoder(
        "unused",
        device=torch.device("cpu"),
        load_model=True,
        hidden_state_indices=_INDICES,
        encoder_group=_SingleRankGroup(),
    )


def _checkpoint(reference: Qwen3VLTextModel) -> list[tuple[str, torch.Tensor]]:
    weights = [(f"model.language_model.{name}", t.to(torch.bfloat16)) for name, t in reference.state_dict().items()]
    # The released text encoder also ships the vision tower, which PR 1 drops.
    weights.append(("model.visual.patch_embed.proj.weight", torch.zeros(1)))
    return weights


def test_captured_states_match_hf_output_hidden_states(monkeypatch):
    config = _tiny_config()
    reference = _reference_model(config)
    encoder = _build_encoder(monkeypatch, config)
    encoder.load_weights(_checkpoint(reference))
    # Compare in float32 so the check isolates layer indexing from bf16 rounding.
    encoder.text_model.to(torch.float32)
    reference.load_state_dict({k: v.to(torch.bfloat16).float() for k, v in reference.state_dict().items()})
    input_ids = torch.tensor([3, 17, 5, 42, 9, 11])

    states = encoder.encode_ids(input_ids)
    with torch.no_grad():
        expected = reference(input_ids=input_ids[None], output_hidden_states=True).hidden_states

    assert len(expected) == _LAYERS + 1
    assert states.shape == (len(_INDICES), len(input_ids), 32)
    for state, index in zip(states, _INDICES, strict=True):
        torch.testing.assert_close(state, expected[index][0], rtol=1e-4, atol=1e-4, msg=f"hidden state {index}")


def test_loads_the_final_norm_and_skips_the_vision_tower(monkeypatch):
    config = _tiny_config()
    encoder = _build_encoder(monkeypatch, config)

    loaded = encoder.load_weights(_checkpoint(_reference_model(config)))

    assert "text_model.norm.weight" in loaded
    assert not any(name.startswith("vision.") for name in loaded)
    assert encoder.encode_ids(torch.tensor([1, 2, 3])).dtype == torch.bfloat16


def test_rejects_image_inputs(monkeypatch):
    encoder = _build_encoder(monkeypatch, _tiny_config())
    encoder.load_weights(_checkpoint(_reference_model(_tiny_config())))

    with pytest.raises(NotImplementedError, match="image inputs"):
        encoder.encode_ids(torch.tensor([1, 2]), pixel_values=torch.zeros(1), image_grid_thw=torch.ones(1, 3))


@pytest.mark.parametrize("indices", [(), (0, 6), (-1,)])
def test_rejects_indices_outside_the_layer_stack(monkeypatch, indices):
    config = _tiny_config()
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", classmethod(lambda cls, *args, **kwargs: config))

    with pytest.raises(ValueError, match="hidden_state_indices"):
        PImageOSSQwen3VLEncoder(
            "unused",
            device=torch.device("cpu"),
            load_model=True,
            hidden_state_indices=indices,
            encoder_group=_SingleRankGroup(),
        )
