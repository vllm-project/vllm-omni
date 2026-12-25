# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for platform-gated default ExactProjectionCache enablement in MiniMax-H3."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.cache import exact_projection_cache
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@dataclass
class _EmptyAttrCacheConfig:
    """Attribute-style cache config without ``minimax_h3_adaln_cache``."""


@dataclass
class _ExplicitAttrCacheConfig:
    """Attribute-style cache config setting ``minimax_h3_adaln_cache`` explicitly."""

    minimax_h3_adaln_cache: bool


class _FakeLinear(nn.Module):
    def __init__(
        self,
        *args,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
        total_num_heads: int | None = None,
        total_num_kv_heads: int | None = None,
        **kwargs,
    ) -> None:
        del kwargs
        super().__init__()
        self.out_features = args[1] if len(args) >= 2 and isinstance(args[1], int) else 1
        self.weight = nn.Parameter(torch.empty(1, dtype=params_dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(1, dtype=params_dtype))
        else:
            self.register_parameter("bias", None)
        self.num_heads = total_num_heads
        self.num_kv_heads = total_num_kv_heads

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.zeros((*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device), None


class _FakeAttnBackend:
    def get_name(self) -> str:
        return "TORCH_SDPA"


class _FakeAttention(nn.Module):
    def __init__(self, **kwargs) -> None:
        del kwargs
        super().__init__()
        self.attn_backend = _FakeAttnBackend()

    def add_schedule_candidate_check(self, check) -> None:
        del check


def _small_od_config() -> OmniDiffusionConfig:
    return OmniDiffusionConfig(
        tf_model_config=TransformerConfig.from_dict(
            {
                "num_layers": 1,
                "token_refiner_num_layers": 1,
                "hidden_size": 8,
                "num_attention_heads": 2,
                "attention_head_dim": 4,
                "ffn_hidden_size": 16,
                "latents_dim": 2,
                "audio_latents_dim": 2,
                "patch_size": (1, 2, 2),
                "text_dim": 6,
                "timestep_input_dim": 4,
                "time_embed_hidden_size": 8,
                "time_embed_dim": 4,
                "adaln_out_features": 18 * 8,
                "final_adaln_out_features": 2 * 8,
                "rope_inv_freq_len": 2,
            }
        ),
        parallel_config=DiffusionParallelConfig(
            ulysses_degree=1,
            use_hsdp=False,
            hsdp_shard_layers=-1,
        ),
    )


def _patch_constructor_deps(monkeypatch: pytest.MonkeyPatch, *, supported: bool, tp_size: int = 1) -> None:
    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(h3, name, _FakeLinear)
    for name in ("ColumnParallelLinear", "RowParallelLinear", "MergedColumnParallelLinear", "QKVParallelLinear"):
        monkeypatch.setattr(blocks, name, _FakeLinear)
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(h3.current_omni_platform, "prefers_exact_projection_cache", lambda: supported)
    monkeypatch.setattr(h3.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(h3.current_omni_platform, "is_npu", lambda: False)


def test_platform_prefers_exact_projection_cache_by_default():
    assert OmniPlatform.prefers_exact_projection_cache() is True


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("cache_config", [{}, None, _EmptyAttrCacheConfig()])
def test_default_adaln_cache_follows_platform_capability(monkeypatch, supported, tp_size, cache_config):
    _patch_constructor_deps(monkeypatch, supported=supported, tp_size=tp_size)
    config = _small_od_config()
    if cache_config is None:
        delattr(config, "cache_config")
    else:
        config.cache_config = cache_config  # type: ignore[assignment]

    model = h3.MiniMaxH3DiTModel(config, diffusers_weights=False)

    expected_max_bytes = 256 * 1024**2 if supported else 0
    assert model.adaln_cache.max_bytes == expected_max_bytes
    assert model.blocks[0].adaln_proj._adaln_cache is model.adaln_cache
    assert model.final_layer.adaln_proj._adaln_cache is model.adaln_cache


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize("explicit_enabled", [True, False])
@pytest.mark.parametrize("config_kind", ["dict", "attr"])
def test_explicit_cache_config_overrides_platform_capability(monkeypatch, supported, explicit_enabled, config_kind):
    _patch_constructor_deps(monkeypatch, supported=supported, tp_size=1)
    config = _small_od_config()
    if config_kind == "dict":
        config.cache_config = {"minimax_h3_adaln_cache": explicit_enabled}
    else:
        attr_cfg = _ExplicitAttrCacheConfig(minimax_h3_adaln_cache=explicit_enabled)
        config.cache_config = attr_cfg  # type: ignore[assignment]

    model = h3.MiniMaxH3DiTModel(config, diffusers_weights=False)

    expected_max_bytes = 256 * 1024**2 if explicit_enabled else 0
    assert model.adaln_cache.max_bytes == expected_max_bytes


def test_platform_disabled_cache_skips_digest_and_tp_vote(monkeypatch):
    _patch_constructor_deps(monkeypatch, supported=False, tp_size=2)
    config = _small_od_config()
    model = h3.MiniMaxH3DiTModel(config, diffusers_weights=False)

    def _forbid(*args, **kwargs):
        raise AssertionError("disabled ExactProjectionCache must not hash inputs or vote across TP ranks")

    monkeypatch.setattr(exact_projection_cache, "tensor_digest", _forbid)
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tp_group", _forbid)

    t_emb = torch.randn(2, 4, dtype=torch.float32)
    model.adaln_cache.prepare(t_emb)
    outputs = model.blocks[0].adaln_proj(t_emb)

    assert len(outputs) == 6
    assert model.adaln_cache.hits == 0
    assert model.adaln_cache.misses == 0


def test_non_boolean_explicit_config_still_raises_when_platform_disables_cache(monkeypatch):
    _patch_constructor_deps(monkeypatch, supported=False, tp_size=1)
    config = _small_od_config()
    config.cache_config = {"minimax_h3_adaln_cache": 1}

    with pytest.raises(ValueError, match="minimax_h3_adaln_cache must be a boolean"):
        h3.MiniMaxH3DiTModel(config, diffusers_weights=False)
