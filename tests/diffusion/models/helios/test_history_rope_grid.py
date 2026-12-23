# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Each history component must derive its own rotary grid.

The mid/long branches used to reuse ``H1``/``W1`` captured from the short
branch, so a request that supplied mid/long history without short history
raised ``UnboundLocalError`` inside the transformer forward. The grid is also
taken from the component's latent shape *before* ``pad_for_3d_conv``, so the
pooled rope at padding boundaries keeps the short-branch values.
"""

import socket

import pytest
import torch
from vllm.model_executor.layers.conv import ConvLayerBase
from vllm.model_executor.layers.linear import LinearBase

from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.models.helios.helios_transformer import (
    HeliosTransformer3DModel,
    center_down_sample_3d,
    history_rope_grid,
    pad_for_3d_conv,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

IN_CHANNELS = 16
HEADS = 4
HEAD_DIM = 16


@pytest.fixture()
def single_rank_tp():
    """Initialize a world-size-1 tensor-parallel group for forward tests."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
    )
    initialize_model_parallel(tensor_parallel_size=1)
    yield
    destroy_model_parallel()
    destroy_distributed_environment()


def _reinit_parameters(model: torch.nn.Module) -> None:
    """Deterministically initialize every parameter of the tiny model.

    The vllm parallel linear layers (QKV/Row/Column) allocate their weights
    with torch.empty and rely on the checkpoint loader to fill them. A test
    model that never loads weights therefore forwards whatever the allocator
    returned; on CI hosts that memory can hold NaN bit patterns, which the
    isfinite assertions would report as a grid failure even though the rotary
    code is correct. Re-initializing the weights makes the forward numerics
    deterministic and the finiteness assertions meaningful.
    """

    def init_module(module: torch.nn.Module) -> None:
        if isinstance(
            module,
            (
                LinearBase,
                ConvLayerBase,
                torch.nn.Linear,
                torch.nn.Conv1d,
                torch.nn.Conv2d,
                torch.nn.Conv3d,
                torch.nn.ConvTranspose2d,
                torch.nn.ConvTranspose3d,
            ),
        ):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, torch.nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    with torch.no_grad():
        model.apply(init_module)
        for module in model.modules():
            weight = getattr(module, "weight", None)
            if (
                isinstance(weight, torch.nn.Parameter)
                and weight.ndim == 1
                and isinstance(
                    module,
                    (
                        torch.nn.LayerNorm,
                        torch.nn.GroupNorm,
                        torch.nn.BatchNorm1d,
                        torch.nn.BatchNorm2d,
                        torch.nn.BatchNorm3d,
                    ),
                )
            ):
                torch.nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    torch.nn.init.zeros_(module.bias)


def _tiny_model() -> HeliosTransformer3DModel:
    """Build the tiny model with the attention backend pinned to TORCH_SDPA.

    Without a diffusion config in scope the Attention layers resolve to the
    platform default, which is FlashAttention on the CUDA/AMD CI images and
    rejects the CPU tensors these tests pass. The platform default on a local
    CPU-only host is SDPA, so the failure is invisible locally. Pin the backend
    the way test_helios_usp_2rank does (via the attention config's default
    spec) so the model builds the same CPU-capable backend everywhere.
    """
    torch.manual_seed(0)
    with set_current_diffusion_config(
        OmniDiffusionConfig.from_kwargs(
            model="test_model",
            dtype=torch.float32,
            diffusion_attention_config={"default": {"backend": "TORCH_SDPA"}},
        )
    ):
        model = HeliosTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=HEADS,
            attention_head_dim=HEAD_DIM,
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS,
            text_dim=32,
            freq_dim=32,
            ffn_dim=128,
            num_layers=1,
            rope_dim=(4, 6, 6),
            has_multi_term_memory_patch=True,
        )
        _reinit_parameters(model)
        for name, parameter in model.named_parameters():
            assert torch.isfinite(parameter).all(), f"Non-finite fixture parameter: {name}"
        return model.eval()


def _assert_sdpa_backend(model: HeliosTransformer3DModel) -> None:
    """The pin must resolve to SDPA, not merely avoid FlashAttention."""
    for block in model.blocks:
        assert block.attn1.attn.attn_backend is SDPABackend
        assert block.attn2.attn.attn_backend is SDPABackend


def _spy_rope(model: HeliosTransformer3DModel) -> list[tuple[int, int, tuple[float, ...]]]:
    calls: list[tuple[int, int, tuple[float, ...]]] = []
    original = model.rope.forward

    def spy(frame_indices, height, width, device):
        calls.append((height, width, tuple(frame_indices.flatten().tolist())))
        return original(frame_indices, height, width, device)

    model.rope.forward = spy  # type: ignore[method-assign]
    return calls


def _rope_call(calls, frame_values):
    target = tuple(float(v) for v in frame_values)
    matched = [c for c in calls if c[2] == target]
    assert matched, f"no rope call for frame indices {target}; got {calls}"
    return matched[0]


def test_short_grid_equals_patch_grid():
    # patch_short uses stride (1, 2, 2) and is not downsampled.
    assert history_rope_grid(48, 80) == (24, 40)


def test_mid_grid_matches_patch_output_after_downsample():
    height, width = history_rope_grid(48, 80)
    assert (height // 2, width // 2) == (12, 20)  # patch_mid stride (2, 4, 4)


def test_long_grid_matches_patch_output_after_downsample():
    height, width = history_rope_grid(48, 80)
    assert (height // 4, width // 4) == (6, 10)  # patch_long stride (4, 8, 8)


def test_grid_ignores_padding():
    # The grid is derived from the unpadded latent: a 50-row latent must yield
    # a 25-row grid (pooled by replication, as the short branch does), not the
    # 26-row grid that padding to 52 would produce.
    assert history_rope_grid(50, 80) == (25, 40)


def test_pooled_rope_shapes_line_up_with_patch_outputs():
    latent = torch.zeros(1, IN_CHANNELS, 2, 6, 16)
    mid_height, mid_width = history_rope_grid(latent.shape[-2], latent.shape[-1])
    rope = torch.zeros(1, HEAD_DIM, 2, mid_height, mid_width)
    pooled = center_down_sample_3d(pad_for_3d_conv(rope, (2, 2, 2)), (2, 2, 2))
    padded_latent = pad_for_3d_conv(latent, (2, 4, 4))
    assert padded_latent.shape[-2] // 4 == pooled.shape[-2]
    assert padded_latent.shape[-1] // 4 == pooled.shape[-1]
    assert padded_latent.shape[-3] // 2 == pooled.shape[-3]


def test_forward_with_mid_history_only(single_rank_tp):
    """Mid history alone must run through forward without the short branch."""
    model = _tiny_model()
    _assert_sdpa_backend(model)
    calls = _spy_rope(model)
    latents = torch.randn(1, IN_CHANNELS, 2, 6, 16)
    mid = torch.randn(1, IN_CHANNELS, 2, 6, 16)
    with torch.no_grad():
        out = model(
            latents,
            timestep=torch.zeros(1, dtype=torch.long),
            encoder_hidden_states=torch.randn(1, 4, 32),
            indices_latents_history_mid=torch.arange(2, dtype=torch.float32).unsqueeze(0) + 5,
            latents_history_mid=mid,
        )
    assert out.sample.shape == latents.shape
    assert torch.isfinite(out.sample).all()
    # height=6 pads to 8 for the (2, 4, 4) mid patch, but the rope grid must
    # come from the unpadded latent (6 // 2 == 3), not from the padded one (4).
    height, width, _ = _rope_call(calls, [5, 6])
    assert (height, width) == history_rope_grid(6, 16) == (3, 8)


def test_forward_with_long_history_only(single_rank_tp):
    """Long history alone must run through forward without the short branch."""
    model = _tiny_model()
    _assert_sdpa_backend(model)
    calls = _spy_rope(model)
    latents = torch.randn(1, IN_CHANNELS, 2, 16, 32)
    long_history = torch.randn(1, IN_CHANNELS, 4, 16, 32)
    with torch.no_grad():
        out = model(
            latents,
            timestep=torch.zeros(1, dtype=torch.long),
            encoder_hidden_states=torch.randn(1, 4, 32),
            indices_latents_history_long=torch.arange(4, dtype=torch.float32).unsqueeze(0) + 7,
            latents_history_long=long_history,
        )
    assert out.sample.shape == latents.shape
    assert torch.isfinite(out.sample).all()
    height, width, _ = _rope_call(calls, [7, 8, 9, 10])
    assert (height, width) == history_rope_grid(16, 32) == (8, 16)


def test_mid_grid_is_independent_of_short_history(single_rank_tp):
    """The mid rope grid must not change when short history is present."""
    # All three components share the latent geometry; H/W are multiples of 8
    # so the long patch (4, 8, 8) aligns with its pooled rope.
    latents = torch.randn(1, IN_CHANNELS, 2, 16, 32)
    short = torch.randn(1, IN_CHANNELS, 2, 16, 32)
    mid = torch.randn(1, IN_CHANNELS, 2, 16, 32)
    long_history = torch.randn(1, IN_CHANNELS, 4, 16, 32)
    mid_indices = torch.arange(2, dtype=torch.float32).unsqueeze(0) + 5

    model = _tiny_model()
    _assert_sdpa_backend(model)
    calls = _spy_rope(model)
    with torch.no_grad():
        model(
            latents,
            timestep=torch.zeros(1, dtype=torch.long),
            encoder_hidden_states=torch.randn(1, 4, 32),
            indices_latents_history_short=torch.arange(2, dtype=torch.float32).unsqueeze(0) + 2,
            indices_latents_history_mid=mid_indices,
            indices_latents_history_long=torch.arange(4, dtype=torch.float32).unsqueeze(0) + 7,
            latents_history_short=short,
            latents_history_mid=mid,
            latents_history_long=long_history,
        )
    with torch.no_grad():
        model(
            latents,
            timestep=torch.zeros(1, dtype=torch.long),
            encoder_hidden_states=torch.randn(1, 4, 32),
            indices_latents_history_mid=mid_indices,
            latents_history_mid=mid,
        )

    assert len([c for c in calls if c[2] == (5.0, 6.0)]) == 2
    assert len([c for c in calls if c[2] == (2.0, 3.0)]) == 1  # short branch ran
    # The first mid call comes from the with-short forward and the second from the
    # mid-only forward; compare the two distinct calls, not one call to itself.
    mid_calls = [c for c in calls if c[2] == (5.0, 6.0)]
    with_short, without_short = mid_calls
    assert with_short is not without_short
    assert with_short[:2] == without_short[:2]
    assert with_short[:2] == history_rope_grid(16, 32)
