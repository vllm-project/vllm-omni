# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Kandinsky ImageSR transformer: checkpoint layout and parity with the reference baked transformer."""

import pytest
import torch
import torch.nn.functional as F
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.models.kandinsky_image_sr_omni.checkpoint_layout import (
    REAL_TRANSFORMER_CONFIG,
    checkpoint_layout,
)
from tests.diffusion.models.kandinsky_image_sr_omni.fixtures import sdpa_diffusion_config
from vllm_omni.diffusion.models.kandinsky_image_sr.kandinsky_image_sr_transformer import (
    Fp32RMSNorm,
    KandinskyImageSRTransformer3DModel,
)
from vllm_omni.diffusion.models.kandinsky_image_sr.request_params import baked_timestep_index

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

TINY = {
    "in_visual_dim": 4,
    "out_visual_dim": 4,
    "time_dim": 8,
    "patch_size": (1, 2, 2),
    "model_dim": 16,
    "ff_dim": 32,
    "num_visual_blocks": 2,
    "axes_dims": (4, 2, 2),
    "baked_timesteps": (0.1, 0.2),
    "baked_latent_size": 4,
}
TINY_CONFIG = {
    "_class_name": "KandinskyImageSRBakedTransformer3DModel",
    **TINY,
    "visual_cond": False,
    "attention_type": "regular",
    "baked_visual_modulation": True,
}


def _build(**overrides) -> KandinskyImageSRTransformer3DModel:
    with sdpa_diffusion_config():
        model = KandinskyImageSRTransformer3DModel(**{**TINY, **overrides})
    return model.eval()


def _randomize(module: torch.nn.Module, seed: int = 0) -> None:
    """Fill every checkpoint tensor with N(0, 0.02); q/k norm weights get N(1, 0.1) so attention is peaked."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, tensor in module.state_dict(keep_vars=True).items():
            if name.endswith(("query_norm.weight", "key_norm.weight")):
                tensor.copy_(1.0 + 0.1 * torch.randn(tensor.shape, generator=generator))
            else:
                tensor.copy_(0.02 * torch.randn(tensor.shape, generator=generator))


def _reference(baked_visual_modulation: bool):
    module = pytest.importorskip("kandinsky_image_sr.baked_transformer")
    ref = module.KandinskyImageSRBakedTransformer3DModel(**TINY, baked_visual_modulation=baked_visual_modulation)
    _randomize(ref)
    return ref.eval()


def _reference_forward(ref, latents: torch.Tensor, t: float) -> torch.Tensor:
    _, height, width, _ = latents.shape
    with torch.no_grad():
        out = ref(
            hidden_states=latents.unsqueeze(1),
            encoder_hidden_states=None,
            timestep=torch.tensor([t * 1000.0]),
            pooled_projections=None,
            visual_rope_pos=(torch.arange(1), torch.arange(height // 2), torch.arange(width // 2)),
            text_rope_pos=None,
            return_dict=False,
        )
    return out.squeeze(1)


def _load(model: KandinskyImageSRTransformer3DModel, state: dict[str, torch.Tensor]) -> set[str]:
    return set(AutoWeightsLoader(model).load_weights(state.items()))


def _latents(batch: int = 1, size: int = 4, seed: int = 1) -> torch.Tensor:
    return torch.randn(batch, size, size, 4, generator=torch.Generator().manual_seed(seed))


def _forward(model: KandinskyImageSRTransformer3DModel, latents: torch.Tensor, t: float) -> torch.Tensor:
    with torch.no_grad():
        return model(latents, torch.tensor([baked_timestep_index(t, model.baked_timesteps)]))


def test_state_dict_matches_layout_of_real_config(dist_env):
    with set_default_torch_dtype(torch.bfloat16), torch.device("meta"), sdpa_diffusion_config():
        model = KandinskyImageSRTransformer3DModel.from_config(REAL_TRANSFORMER_CONFIG)
    state = model.state_dict()
    expected = checkpoint_layout(REAL_TRANSFORMER_CONFIG)
    assert {k: tuple(v.shape) for k, v in state.items()} == {k: shape for k, (shape, _) in expected.items()}
    assert len(state) == 707
    assert state["time_embed_table"].dtype == torch.float32
    assert state["visual_transformer_blocks.0.xattn_bias_table"].dtype == torch.float32
    assert state["visual_transformer_blocks.0.visual_modulation_table"].dtype == torch.bfloat16


def test_state_dict_matches_layout_of_module_revision(dist_env):
    config = {**REAL_TRANSFORMER_CONFIG, "baked_visual_modulation": False}
    with set_default_torch_dtype(torch.bfloat16), torch.device("meta"), sdpa_diffusion_config():
        model = KandinskyImageSRTransformer3DModel.from_config(config)
    state = model.state_dict()
    assert {k: tuple(v.shape) for k, v in state.items()} == {
        k: shape for k, (shape, _) in checkpoint_layout(config).items()
    }
    assert len(state) == 757


@pytest.mark.parametrize("t", [0.1, 0.2])
def test_matches_reference_module_branch(dist_env, reference_rotary, t):
    ref = _reference(baked_visual_modulation=False)
    ours = _build(baked_visual_modulation=False)
    assert _load(ours, ref.state_dict()) == set(ours.state_dict())
    latents = _latents()
    torch.testing.assert_close(_forward(ours, latents, t), _reference_forward(ref, latents, t), rtol=1e-4, atol=2e-5)


def test_table_branch_matches_module_branch(dist_env):
    module_model = _build(baked_visual_modulation=False)
    _randomize(module_model)
    state = {k: v for k, v in module_model.state_dict().items() if ".visual_modulation." not in k}
    with torch.no_grad():
        for index, block in enumerate(module_model.visual_transformer_blocks):
            rows = [block.visual_modulation(row) for row in module_model.time_embed_table.split(1)]
            attention, _, feed_forward = torch.cat(rows).chunk(3, dim=-1)
            state[f"visual_transformer_blocks.{index}.visual_modulation_table"] = torch.cat(
                (attention, feed_forward), dim=-1
            )
    table_model = _build(baked_visual_modulation=True)
    assert _load(table_model, state) == set(table_model.state_dict())
    latents = _latents()
    for t in (0.1, 0.2):
        torch.testing.assert_close(_forward(table_model, latents, t), _forward(module_model, latents, t))


def test_batch_of_tiles_equals_single_tiles(dist_env):
    model = _build()
    _randomize(model)
    latents = _latents(batch=2)
    batched = _forward(model, latents, 0.2)
    singles = torch.cat([_forward(model, latents[i : i + 1], 0.2) for i in range(2)])
    assert batched.shape == (2, 4, 4, 4)
    torch.testing.assert_close(batched, singles, rtol=1e-5, atol=1e-6)


def test_qk_norm_is_fp32(dist_env):
    attention = _build().visual_transformer_blocks[0].self_attention
    assert type(attention.query_norm) is Fp32RMSNorm
    assert type(attention.key_norm) is Fp32RMSNorm

    with set_default_torch_dtype(torch.bfloat16):
        norm = Fp32RMSNorm(8)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 8))
    x = (0.01 * torch.randn(3, 8, generator=torch.Generator().manual_seed(2))).to(torch.bfloat16)
    out = norm(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, F.rms_norm(x.float(), (8,), norm.weight.float(), None).to(torch.bfloat16))


@pytest.mark.parametrize(
    "patch",
    [
        {"_class_name": "Kandinsky5Transformer3DModel"},
        {"visual_cond": True},
        {"attention_type": "nabla"},
        {"baked_timesteps": []},
        {"axes_dims": [4, 2, 1]},
    ],
)
def test_from_config_rejects(dist_env, patch):
    with pytest.raises(ValueError), sdpa_diffusion_config():
        KandinskyImageSRTransformer3DModel.from_config({**TINY_CONFIG, **patch})


def test_from_config_builds_tiny_model(dist_env):
    with sdpa_diffusion_config():
        model = KandinskyImageSRTransformer3DModel.from_config(TINY_CONFIG)
    assert len(model.visual_transformer_blocks) == 2
    assert model.visual_transformer_blocks[0].visual_modulation_table.shape == (2, 96)


def test_forward_rejects_wrong_latent_size(dist_env):
    model = _build()
    with pytest.raises(ValueError, match="4x4"):
        model(_latents(size=6), torch.tensor([0]))
