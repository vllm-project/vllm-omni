# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU checks for the numerics compatibility helpers of the LingBot-VA runtime."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.lingbot_va.native_model import WanRotaryPosEmbed
from vllm_omni.diffusion.models.lingbot_va.native_runtime import (
    _bind_legacy_attention_rms_norm,
    _legacy_rms_norm_forward,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _expected_base(dim: int, theta: float = 10000.0) -> torch.Tensor:
    positions = torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2]
    return 1.0 / (theta ** (positions / dim))


def _rope(head_dim: int = 96) -> WanRotaryPosEmbed:
    return WanRotaryPosEmbed(head_dim, (1, 2, 2), 16)


def _assert_tables(rope: WanRotaryPosEmbed) -> None:
    for name in ("f", "h", "w"):
        table = getattr(rope, name + "_freqs_base")
        assert table.device.type == "cpu"
        assert table.dtype == torch.float64
        torch.testing.assert_close(table, _expected_base(getattr(rope, name + "_dim")), rtol=0, atol=0)


def test_rope_base_tables_stay_on_cpu_float64_under_foreign_default_device():
    with torch.device("meta"):
        rope = _rope()
    _assert_tables(rope)


def test_rope_base_tables_ignore_default_dtype():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        rope = _rope()
    finally:
        torch.set_default_dtype(previous)
    _assert_tables(rope)


# Fixed bf16 inputs and the expected output of the float32 RMSNorm formula
# that the torch 2.10 reference norm applied. The constants were captured from
# an independent float32 ``torch.nn.functional.rms_norm`` evaluation, so the
# test fails if the compatibility shim drifts from the recorded numerics.
_RMSNORM_WEIGHT = (
    0.49625658988952637,
    0.7682217955589294,
    0.08847743272781372,
    0.13203048706054688,
    0.30742281675338745,
    0.6340786814689636,
    0.4900934100151062,
    0.8964447379112244,
)
_RMSNORM_INPUT = (
    (-0.35546875, 0.4375, 0.4921875, -0.2041015625, -0.08837890625, 0.5234375, -0.6640625, 0.8515625),
    (-1.046875, -1.34375, 0.78515625, 0.9921875, -0.193359375, -0.30859375, 0.50390625, -0.859375),
    (0.46875, -0.1572265625, 1.4453125, 0.265625, 0.166015625, 0.875, -0.1435546875, -0.11181640625),
    (0.93359375, 1.2578125, 2.0, 0.0537109375, 0.6171875, -0.412109375, -0.83984375, -2.3125),
    (-0.2158203125, -0.7421875, 0.5625, 0.259765625, -0.173828125, -0.6796875, 0.9375, 0.48828125),
    (1.203125, 0.08447265625, -1.203125, -0.004791259765625, -0.51953125, -0.306640625, -1.578125, 1.703125),
)
_RMSNORM_GOLDEN = (
    (-0.34765625, 0.6640625, 0.0859375, -0.05322265625, -0.0537109375, 0.65625, -0.64453125, 1.5078125),
    (-0.62109375, -1.234375, 0.0830078125, 0.15625, -0.07080078125, -0.2333984375, 0.294921875, -0.91796875),
    (0.365234375, -0.1904296875, 0.201171875, 0.05517578125, 0.080078125, 0.875, -0.11083984375, -0.158203125),
    (0.36328125, 0.7578125, 0.138671875, 0.00555419921875, 0.1484375, -0.2041015625, -0.322265625, -1.625),
    (-0.1884765625, -1.0, 0.08740234375, 0.060302734375, -0.09375, -0.7578125, 0.80859375, 0.76953125),
    (0.57421875, 0.0625, -0.1025390625, -0.000606536865234375, -0.1533203125, -0.1865234375, -0.7421875, 1.46875),
)


def _bf16_rms_formula(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_fp32 = x.float()
    normalized = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(x.dtype)


def test_legacy_rms_norm_forward_matches_recorded_golden():
    norm = torch.nn.RMSNorm(8, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor(_RMSNORM_WEIGHT))
    x = torch.tensor(_RMSNORM_INPUT, dtype=torch.bfloat16)
    actual = _legacy_rms_norm_forward(norm, x)
    golden = torch.tensor(_RMSNORM_GOLDEN, dtype=torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, golden)


def test_bind_legacy_attention_rms_norm_rebinds_only_rmsnorm():
    class Attention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm_q = torch.nn.RMSNorm(8, eps=1e-6)
            self.other = torch.nn.LayerNorm(8)

    attention = Attention()
    original_layer_norm_forward = attention.other.forward
    _bind_legacy_attention_rms_norm(attention)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        attention.norm_q.weight.copy_(torch.rand(8, generator=generator))
    x = torch.randn(4, 8, generator=generator, dtype=torch.bfloat16)
    expected = _bf16_rms_formula(x, attention.norm_q.weight, 1e-6)
    assert torch.equal(attention.norm_q(x), expected)
    assert attention.norm_q.forward.__func__ is _legacy_rms_norm_forward
    assert attention.other.forward == original_layer_norm_forward


def test_repeat_for_cfg_restores_batch_dimension_when_guidance_is_disabled() -> None:
    from vllm_omni.diffusion.models.lingbot_va.native_runtime import (
        LingBotLiberoRuntimeConfig,
        LingBotNativeRuntime,
    )

    runtime = LingBotNativeRuntime(
        "unused-checkpoint",
        device="cpu",
        dtype="bfloat16",
        config=LingBotLiberoRuntimeConfig(guidance_scale=1.0, action_guidance_scale=1.0),
        attention_backend="torch",
    )
    assert runtime.use_cfg is False
    frames, tokens = 4, 6
    inputs = {
        "noisy_latents": torch.zeros(1, 3, frames, 2, 2),
        "grid_id": torch.zeros(4, tokens),
        "timesteps": torch.zeros(frames),
        "text_emb": torch.zeros(1, 5, 8),
    }
    repeated = runtime._repeat_for_cfg(inputs)
    assert repeated["grid_id"].shape == (1, 4, tokens)
    assert repeated["timesteps"].shape == (1, frames)
    assert repeated["text_emb"].shape == (1, 5, 8)


def _bare_runtime(config):
    from vllm_omni.diffusion.models.lingbot_va.native_runtime import LingBotNativeRuntime

    return LingBotNativeRuntime(
        "unused-checkpoint",
        device="cpu",
        dtype="bfloat16",
        config=config,
        attention_backend="torch",
    )


def test_reset_seeds_rngs_for_seeds_above_numpy_uint32_range() -> None:
    from vllm_omni.diffusion.models.lingbot_va.native_runtime import LingBotLiberoRuntimeConfig

    runtime = _bare_runtime(LingBotLiberoRuntimeConfig())

    class _FakeTransformer:
        def clear_cache(self, cache_name: str) -> None:
            pass

        def create_empty_cache(self, *args: object, **kwargs: object) -> None:
            pass

    class _FakeStreamingVae:
        def clear_cache(self) -> None:
            pass

    runtime._require_loaded = lambda: None
    runtime._encode_prompt = lambda prompt: None
    runtime.transformer = _FakeTransformer()
    runtime.streaming_vae = _FakeStreamingVae()
    previous_seed = torch.initial_seed()
    try:
        for seed in (2**32 - 1, 2**32, 2**40):
            runtime.reset(prompt="task", seed=seed)
            assert torch.initial_seed() == seed
    finally:
        torch.manual_seed(previous_seed)


def test_prompt_encoding_follows_use_cfg_when_only_action_guidance_is_enabled() -> None:
    from vllm_omni.diffusion.models.lingbot_va.native_runtime import LingBotLiberoRuntimeConfig

    runtime = _bare_runtime(LingBotLiberoRuntimeConfig(guidance_scale=1.0, action_guidance_scale=2.0))
    assert runtime.use_cfg is True

    class _FakeTokenizer:
        def __call__(self, texts: list[str], **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                input_ids=torch.ones((1, 4), dtype=torch.long),
                attention_mask=torch.ones((1, 4), dtype=torch.long),
            )

    class _FakeTextEncoder:
        def __call__(self, ids: torch.Tensor, mask: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=torch.ones((1, ids.shape[1], 8)))

    runtime.tokenizer = _FakeTokenizer()
    runtime.text_encoder = _FakeTextEncoder()
    runtime._encode_prompt("task")

    assert runtime.prompt_embeds is not None
    assert runtime.negative_prompt_embeds is not None
    assert runtime.prompt_embeds.shape == (1, 512, 8)
    assert runtime.negative_prompt_embeds.shape == (1, 512, 8)
    repeated = runtime._repeat_for_cfg(
        {
            "noisy_latents": torch.zeros(1, 2, 4, 2, 2),
            "grid_id": torch.zeros(4, 6),
            "timesteps": torch.zeros(4),
            "text_emb": runtime.prompt_embeds.clone(),
        }
    )
    assert repeated["text_emb"].shape[0] == 2
