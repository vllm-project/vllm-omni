# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Config-layer tests for the hybrid-Mamba2 Audio8 checkpoint variant (0.1b).

The two checkpoints share ``model_type = "arktts"`` but not their slow branch:
the 0.6b is dense/Qwen2-shaped, the 0.1b declares ``slow_backbone = "falcon_h1"``
and is muP-scaled. These tests pin the flat-field -> config mapping for both, so
a future edit cannot silently route the 0.1b through the dense class.
"""

import pytest
from transformers import FalconH1Config

from vllm_omni.model_executor.models.audio8_tts.configuration_audio8_tts import (
    Audio8TTSConfig,
    Audio8TTSHybridSlowARConfig,
    Audio8TTSSlowARConfig,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

#: Flat fields from Audio8-TTS-Preview-0.1b ``config.json`` (trimmed to the ones
#: this module maps; the full file also carries codec/fast/RAS fields).
CONFIG_0P1B = {
    "architectures": ["ArkttsModel"],
    "model_type": "arktts",
    "slow_backbone": "falcon_h1",
    "vocab_size": 69633,
    "dim": 512,
    "hidden_size": 512,
    "n_layer": 24,
    "n_head": 8,
    "n_local_heads": 2,
    "head_dim": 64,
    "intermediate_size": 768,
    "max_seq_len": 2048,
    "rope_base": 100000000000.0,
    "norm_eps": 1e-05,
    "attention_qkv_bias": False,
    "attention_qk_norm": False,
    "embedding_multiplier": 0.10888671875,
    "lm_head_multiplier": 0.078125,
    "mlp_multipliers": [1.0, 1.0],
    "ssm_multipliers": [1.0, 1.0, 1.0, 1.0, 1.0],
    "mamba_d_ssm": 768,
    "mamba_n_heads": 24,
    "mamba_d_state": 64,
    "mamba_d_conv": 4,
    "mamba_chunk_size": 128,
    "mamba_expand": 2,
    "mamba_n_groups": 1,
    "codebook_size": 4096,
    "num_codebooks": 10,
    "semantic_begin_id": 65537,
    "semantic_end_id": 69632,
    "eos_token_id": 228,
    "pad_token_id": 0,
    "n_fast_layer": 4,
    "fast_dim": 512,
    "fast_n_head": 8,
    "fast_n_local_heads": 2,
    "fast_head_dim": 64,
    "fast_intermediate_size": 4864,
}

#: Minimal 0.6b-shaped config: no ``slow_backbone``, no muP scalars.
CONFIG_0P6B_BACKBONE_FIELDS = {
    "model_type": "arktts",
    "vocab_size": 155776,
    "dim": 896,
    "n_layer": 24,
    "n_head": 14,
    "n_local_heads": 2,
    "head_dim": 64,
    "intermediate_size": 4864,
    "max_seq_len": 2048,
    "rope_base": 1000000.0,
    "eos_token_id": 151645,
    "pad_token_id": 151643,
    "semantic_begin_id": 151678,
    "semantic_end_id": 155773,
}


def test_0p1b_selects_hybrid_slow_ar_config():
    cfg = Audio8TTSConfig(**CONFIG_0P1B)
    text_config = cfg.get_text_config()

    assert isinstance(text_config, Audio8TTSHybridSlowARConfig)
    # The wrap in ``audio8_tts_hybrid_slow_ar`` hands this object straight to
    # vLLM's native FalconH1ForCausalLM, so the isinstance check is load-bearing.
    assert isinstance(text_config, FalconH1Config)
    assert cfg.slow_backbone == "falcon_h1"


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("vocab_size", 69633),
        ("hidden_size", 512),
        ("num_hidden_layers", 24),
        ("num_attention_heads", 8),
        ("num_key_value_heads", 2),
        ("head_dim", 64),
        ("intermediate_size", 768),
        ("max_position_embeddings", 2048),
        ("mamba_d_ssm", 768),
        ("mamba_n_heads", 24),
        ("mamba_d_state", 64),
        ("mamba_d_conv", 4),
        ("mamba_chunk_size", 128),
        ("mamba_expand", 2),
        ("mamba_n_groups", 1),
        # The arktts ``attention_qkv_bias`` is the FalconH1 ``attention_bias``;
        # the 0.1b declares both as False and the hybrid config must see it.
        ("attention_bias", False),
        ("semantic_begin_id", 65537),
        ("semantic_end_id", 69632),
        ("eos_token_id", 228),
        ("pad_token_id", 0),
        ("codebook_size", 4096),
        ("num_codebooks", 10),
    ],
)
def test_0p1b_flat_fields_map_onto_hybrid_config(field, expected):
    text_config = Audio8TTSConfig(**CONFIG_0P1B).get_text_config()
    assert getattr(text_config, field) == expected


def test_0p1b_mup_scalars_survive():
    text_config = Audio8TTSConfig(**CONFIG_0P1B).get_text_config()

    # Both are absent from the 0.6b config and would be 1.0 defaults if dropped;
    # the slow-AR stage must apply them (see issue #6495 design note).
    assert text_config.embedding_multiplier == pytest.approx(0.10888671875)
    assert text_config.lm_head_multiplier == pytest.approx(0.078125)


def test_0p1b_rope_theta_uses_new_style_parameters():
    text_config = Audio8TTSConfig(**CONFIG_0P1B).get_text_config()

    assert text_config.rope_parameters["rope_theta"] == pytest.approx(1e11)
    assert text_config.rope_parameters["rope_type"] == "default"


def _vllm_config_stub(hf_config, *, tp_world_size: int = 1, num_speculative_tokens: int = 0):
    """Just enough of ``VllmConfig`` for the mamba shape hook."""
    from types import SimpleNamespace

    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_world_size),
        num_speculative_tokens=num_speculative_tokens,
    )


def test_hybrid_forwards_the_attention_bias_flag():
    """``attention_qkv_bias`` must reach FalconH1's ``attention_bias``.

    Both are named parameters of the outer config, so a passthrough over
    ``**kwargs`` can never see them -- the flag has to be mapped explicitly or a
    hybrid checkpoint that enables the bias silently builds bias-free attention.
    """
    cfg = Audio8TTSConfig(**{**CONFIG_0P1B, "attention_qkv_bias": True, "attention_bias": True})
    assert cfg.get_text_config().attention_bias is True


def test_hybrid_rejects_disagreeing_attention_bias_spellings():
    with pytest.raises(ValueError, match="spellings of one flag"):
        Audio8TTSConfig(**{**CONFIG_0P1B, "attention_qkv_bias": True, "attention_bias": False})


def test_hybrid_rejects_qk_norm():
    """FalconH1 attention has no q/k norm, so the flag cannot be dropped."""
    with pytest.raises(ValueError, match="no q/k norm"):
        Audio8TTSConfig(**{**CONFIG_0P1B, "attention_qk_norm": True})


def test_unknown_slow_backbone_is_rejected():
    """A typo must not silently select the dense Qwen2 topology."""
    with pytest.raises(ValueError, match="unsupported slow_backbone"):
        Audio8TTSConfig(**{**CONFIG_0P1B, "slow_backbone": "falcon_H1"})


def test_nested_only_hybrid_is_rejected_instead_of_using_0_6b_defaults():
    """transformers 4.x materializes ``sub_configs`` before ``__init__`` runs.

    A checkpoint that ships only a nested ``text_config`` then arrives as a dense
    instance with no flat geometry, and rebuilding from the flat fields would
    silently use the 0.6b defaults (dim=896) -- refuse instead.
    """
    nested = Audio8TTSSlowARConfig(hidden_size=512, num_hidden_layers=24)
    with pytest.raises(ValueError, match="flat geometry"):
        Audio8TTSConfig(slow_backbone="falcon_h1", text_config=nested)


def test_nested_hybrid_dict_builds_the_hybrid_class():
    """A nested dict in FalconH1 names is used as-is, not replaced by defaults."""
    cfg = Audio8TTSConfig(
        slow_backbone="falcon_h1",
        attention_qkv_bias=True,
        text_config={
            "hidden_size": 512,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 768,
            "mamba_d_ssm": 768,
            "mamba_n_heads": 24,
            "mamba_d_state": 64,
        },
    )
    text_config = cfg.get_text_config()
    assert isinstance(text_config, Audio8TTSHybridSlowARConfig)
    assert text_config.hidden_size == 512
    # The dict omits the flag, so the value reconciled from the outer fields must
    # reach it -- a nested config that silently took FalconH1's default would
    # build bias-free attention for a checkpoint that asked for the bias.
    assert text_config.attention_bias is True


def test_nested_hybrid_dict_may_declare_its_own_attention_bias():
    cfg = Audio8TTSConfig(
        slow_backbone="falcon_h1",
        attention_qkv_bias=True,
        text_config={"hidden_size": 512, "attention_bias": True},
    )
    assert cfg.get_text_config().attention_bias is True


def test_nested_hybrid_dict_rejects_a_disagreeing_attention_bias():
    with pytest.raises(ValueError, match="spellings of one flag"):
        Audio8TTSConfig(
            slow_backbone="falcon_h1",
            attention_qkv_bias=True,
            text_config={"hidden_size": 512, "attention_bias": False},
        )


def test_unknown_slow_backbone_is_rejected_by_the_resolver():
    cfg = Audio8TTSConfig(**CONFIG_0P6B_BACKBONE_FIELDS)
    cfg.slow_backbone = "falcon_H1"  # a hand-built/mutated config
    from vllm_omni.model_executor.models.audio8_tts.pipeline import resolve_audio8_pipeline

    with pytest.raises(ValueError, match="unsupported slow_backbone"):
        resolve_audio8_pipeline(cfg)


def test_mamba_state_shapes_match_the_calculator():
    """Pin the copied body against the calculator it delegates the math to."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    from vllm_omni.model_executor.models.audio8_tts.audio8_tts_hybrid_slow_ar import (
        Audio8TTSHybridSlowARForConditionalGeneration,
    )

    cfg = Audio8TTSConfig(**CONFIG_0P1B)
    text_config = cfg.get_text_config()
    expected = MambaStateShapeCalculator.mamba2_state_shape(
        intermediate_size=768,
        tp_world_size=1,
        n_groups=1,
        num_heads=24,
        head_dim=text_config.mamba_d_head,
        state_size=64,
        conv_kernel=4,
        num_spec=0,
    )

    shape_from_config = Audio8TTSHybridSlowARForConditionalGeneration.get_mamba_state_shape_from_config
    assert shape_from_config(_vllm_config_stub(cfg)) == expected


def test_mamba_state_shapes_use_the_expand_fallback():
    """``mamba_d_ssm=None`` must size the cache from ``mamba_expand * hidden``."""
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    from vllm_omni.model_executor.models.audio8_tts.audio8_tts_hybrid_slow_ar import (
        Audio8TTSHybridSlowARForConditionalGeneration,
    )

    cfg = Audio8TTSConfig(**{**CONFIG_0P1B, "mamba_d_ssm": None, "mamba_n_heads": 16})
    text_config = cfg.get_text_config()
    assert text_config.mamba_d_ssm is None
    expected = MambaStateShapeCalculator.mamba2_state_shape(
        intermediate_size=2 * 512,  # mamba_expand * hidden_size
        tp_world_size=1,
        n_groups=1,
        num_heads=16,
        head_dim=text_config.mamba_d_head,
        state_size=64,
        conv_kernel=4,
        num_spec=0,
    )

    shape_from_config = Audio8TTSHybridSlowARForConditionalGeneration.get_mamba_state_shape_from_config
    assert shape_from_config(_vllm_config_stub(cfg)) == expected


def test_0p1b_fast_ar_config_is_config_driven():
    fast_ar_config = Audio8TTSConfig(**CONFIG_0P1B).fast_ar_config

    assert fast_ar_config.hidden_size == 512
    assert fast_ar_config.num_attention_heads == 8
    assert fast_ar_config.num_key_value_heads == 2
    assert fast_ar_config.num_hidden_layers == 4
    assert fast_ar_config.intermediate_size == 4864


def test_0p6b_backbone_fields_still_select_the_dense_path():
    """Regression guard: no ``slow_backbone`` must keep the Qwen2-shaped class."""
    cfg = Audio8TTSConfig(**CONFIG_0P6B_BACKBONE_FIELDS)
    text_config = cfg.get_text_config()

    assert isinstance(text_config, Audio8TTSSlowARConfig)
    assert not isinstance(text_config, FalconH1Config)
    assert cfg.slow_backbone is None
    assert text_config.hidden_size == 896
    assert text_config.rope_parameters["rope_theta"] == pytest.approx(1e6)


class TestAudio8PipelineResolver:
    def test_routes_by_slow_backbone(self):
        from vllm_omni.model_executor.models.audio8_tts.pipeline import (
            AUDIO8_TTS_HYBRID_PIPELINE,
            AUDIO8_TTS_PIPELINE,
            resolve_audio8_pipeline,
        )

        assert resolve_audio8_pipeline(Audio8TTSConfig(**CONFIG_0P1B)) is AUDIO8_TTS_HYBRID_PIPELINE
        assert resolve_audio8_pipeline(Audio8TTSConfig(**CONFIG_0P6B_BACKBONE_FIELDS)) is AUDIO8_TTS_PIPELINE

    def test_rejects_foreign_and_missing_config(self):
        from transformers import PretrainedConfig

        from vllm_omni.model_executor.models.audio8_tts.pipeline import resolve_audio8_pipeline

        assert resolve_audio8_pipeline(PretrainedConfig()) is None
        assert resolve_audio8_pipeline(None) is None

    def test_serialized_config_round_trips_to_the_hybrid_class(self):
        """Neither the class nor any dimension may change across to_dict()/from_dict().

        ``sub_configs`` routes a serialized ``text_config`` back to the dense class,
        and the flat geometry is only preserved because ``Audio8TTSConfig`` stores it
        as attributes -- assert the values, not just the class, or a silent fallback
        to the 0.6b defaults would pass.
        """
        original = Audio8TTSConfig(**CONFIG_0P1B)
        restored = Audio8TTSConfig.from_dict(original.to_dict())

        assert restored.slow_backbone == "falcon_h1"
        assert isinstance(restored.get_text_config(), Audio8TTSHybridSlowARConfig)

        before, after = original.get_text_config(), restored.get_text_config()
        for field in (
            "hidden_size",
            "num_hidden_layers",
            "intermediate_size",
            "vocab_size",
            "mamba_d_ssm",
            "mamba_n_heads",
            "mamba_d_state",
            "mamba_d_conv",
            "attention_bias",
            "semantic_begin_id",
            "semantic_end_id",
        ):
            assert getattr(after, field) == getattr(before, field), field
        assert restored.fast_ar_config.vocab_size == original.fast_ar_config.vocab_size
