# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeLinear
from vllm_omni.diffusion.attention.backends import flash_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.utils import fa, rocm_h3_fmha
from vllm_omni.diffusion.attention.backends.utils.rocm_h3_bounds import has_packed_fmha_bounds, packed_cu_seqlens
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionScheduleConfig,
    AttentionSpec,
    BlockSparseAttentionSpec,
    OmniDiffusionConfig,
    RocmH3GroupedFMHASpec,
)
from vllm_omni.diffusion.models.minimax_h3.attention import flash_h3
from vllm_omni.diffusion.models.minimax_h3.attention.flash_h3 import MiniMaxH3FlashAttentionImpl

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("position", ["default", "per_role"])
def test_h3_grouped_discovery_preserves_selected_block_startup(monkeypatch, position):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    sparse = BlockSparseAttentionSpec(name="block_sparse")
    config = AttentionConfig(default=sparse) if position == "default" else AttentionConfig(per_role={"self": sparse})
    od_config = OmniDiffusionConfig(diffusion_attention_config=config)
    pipeline = pipeline_module.MiniMaxH3Pipeline.__new__(pipeline_module.MiniMaxH3Pipeline)

    def stop_before_model_loading():
        raise RuntimeError("attention configuration initialized")

    monkeypatch.setattr(pipeline_module, "get_local_device", stop_before_model_loading)
    with pytest.raises(RuntimeError, match="attention configuration initialized"):
        pipeline.__init__(od_config=od_config)
    assert not pipeline._rocm_h3_grouped_fmha


def test_h3_grouped_fmha_typed_option():
    config = AttentionConfig(per_role={"self": {"backend": "FLASH_ATTN", "rocm_h3_grouped_fmha": {"enabled": True}}})
    spec = config.per_role["self"]
    assert isinstance(spec, AttentionSpec)
    assert isinstance(spec.rocm_h3_grouped_fmha, RocmH3GroupedFMHASpec)
    assert spec.backend_kwargs() == {"rocm_h3_grouped_fmha": True}
    restored = AttentionConfig(
        per_role={"self": {"backend": "FLASH_ATTN", "rocm_h3_grouped_fmha": asdict(spec.rocm_h3_grouped_fmha)}}
    )
    assert restored.per_role["self"].backend_kwargs() == spec.backend_kwargs()
    assert AttentionSpec("FLASH_ATTN").backend_kwargs() is None
    assert AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha={}).backend_kwargs() is None
    assert AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha=RocmH3GroupedFMHASpec()).backend_kwargs() is None
    with pytest.raises(ValueError, match="requires the FLASH_ATTN"):
        AttentionSpec("TORCH_SDPA", rocm_h3_grouped_fmha={"enabled": True})
    with pytest.raises(TypeError, match="boolean"):
        AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha={"enabled": "false"})
    with pytest.raises(TypeError, match="Expected dict or RocmH3GroupedFMHASpec"):
        AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha=True)
    with pytest.raises(TypeError, match="unexpected keyword"):
        AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha={"enable": True})


@pytest.mark.parametrize("position", ["default", "per_role", "profile_default", "profile_role"])
@pytest.mark.parametrize("enabled", [False, True])
def test_h3_grouped_discovery_reads_typed_options(monkeypatch, position, enabled):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    spec = AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha={"enabled": enabled})
    config = AttentionConfig(default=spec) if position.endswith("default") else AttentionConfig(per_role={"self": spec})
    scheduled = position.startswith("profile")
    od_config = OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig() if scheduled else config,
        diffusion_attention_schedule=AttentionScheduleConfig(profiles={"grouped": config}, default=[])
        if scheduled
        else None,
    )
    pipeline = pipeline_module.MiniMaxH3Pipeline.__new__(pipeline_module.MiniMaxH3Pipeline)

    def stop_before_model_loading():
        raise RuntimeError("attention configuration initialized")

    monkeypatch.setattr(pipeline_module, "get_local_device", stop_before_model_loading)
    with pytest.raises(RuntimeError, match="attention configuration initialized"):
        pipeline.__init__(od_config=od_config)
    assert pipeline._rocm_h3_grouped_fmha is enabled


@pytest.mark.parametrize("scenario", ["enabled", "disabled", "causal", "cross", "scale", "other_fa", "deterministic"])
def test_only_h3_override_enables_grouped_attention(monkeypatch, mocker, scenario):
    monkeypatch.setattr(fa, "IS_AITER", scenario != "other_fa")
    monkeypatch.setattr(fa, "IS_FLASH_ATTN_4", False)
    monkeypatch.setattr(flash_h3.current_omni_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        flash_attn,
        "get_current_diffusion_config_or_none",
        lambda: mocker.Mock(fa_deterministic=scenario == "deterministic"),
    )
    kwargs = dict(
        num_heads=56,
        head_size=128,
        softmax_scale=0.5 if scenario == "scale" else 128**-0.5,
        causal=scenario == "causal",
        role="cross" if scenario == "cross" else "self",
        backend_kwargs={"rocm_h3_grouped_fmha": scenario != "disabled"},
    )
    assert MiniMaxH3FlashAttentionImpl(**kwargs).rocm_h3_grouped_fmha is (scenario == "enabled")
    assert not hasattr(flash_attn.FlashAttentionImpl(**kwargs), "rocm_h3_grouped_fmha")


_GROUPED = AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha={"enabled": True})


@pytest.mark.parametrize(
    ("scenario", "registered"),
    [
        ("no_config", False),
        ("plain", False),
        ("disabled", False),
        ("default", True),
        ("dit_role", True),
        ("other_role", False),
        ("profile", True),
    ],
)
def test_h3_registers_grouped_override_only_when_enabled_for_role(monkeypatch, scenario, registered):
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks

    attention_config = {
        "plain": AttentionConfig(default=AttentionSpec("FLASH_ATTN")),
        "disabled": AttentionConfig(default=AttentionSpec("FLASH_ATTN", rocm_h3_grouped_fmha={"enabled": False})),
        "default": AttentionConfig(default=_GROUPED),
        "dit_role": AttentionConfig(per_role={"minimax_h3.dit": _GROUPED}),
        "other_role": AttentionConfig(per_role={"cross": _GROUPED}),
        "profile": AttentionConfig(),
    }.get(scenario)
    schedule = (
        AttentionScheduleConfig(profiles={"grouped": AttentionConfig(default=_GROUPED)}, default=[])
        if scenario == "profile"
        else None
    )
    od_config = (
        None
        if scenario == "no_config"
        else SimpleNamespace(diffusion_attention_config=attention_config, diffusion_attention_schedule=schedule)
    )
    monkeypatch.setattr(flash_h3, "get_current_diffusion_config_or_none", lambda: od_config)
    # Registration no longer depends on the platform: ROCm without the opt-in keeps stock FLASH_ATTN.
    monkeypatch.setattr(flash_h3.current_omni_platform, "is_rocm", lambda: True)
    overrides = {}

    class RecordingAttention(torch.nn.Module):
        def __init__(self, **options):
            super().__init__()
            assert options["role"] == "minimax_h3.dit" and options["role_category"] == "self"
            overrides.update(options["impl_overrides"])
            self.attn_backend = flash_attn.FlashAttentionBackend

        def add_schedule_candidate_check(self, check):
            del check

    monkeypatch.setattr(blocks, "build_attention", RecordingAttention)
    monkeypatch.setattr(blocks, "QKVParallelLinear", _FakeLinear)
    monkeypatch.setattr(blocks, "RowParallelLinear", _FakeLinear)
    blocks.MiniMaxH3Attention(
        blocks.MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=64, hidden_size=128),
        None,
        prefix="blocks.0.attn",
    )
    assert (overrides.get("FLASH_ATTN") is MiniMaxH3FlashAttentionImpl) is registered
    assert "FASTVIDEO_VSA" in overrides


@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("usable", None),
        ("not_requested", None),
        ("cuda", "not ROCm"),
        ("rocm_without_aiter", "not backed by AITER"),
    ],
)
def test_h3_grouped_option_warns_when_unusable(monkeypatch, mocker, scenario, reason):
    monkeypatch.setattr(fa, "IS_AITER", scenario != "rocm_without_aiter")
    monkeypatch.setattr(fa, "IS_FLASH_ATTN_4", False)
    monkeypatch.setattr(flash_h3.current_omni_platform, "is_rocm", lambda: scenario != "cuda")
    monkeypatch.setattr(flash_attn, "get_current_diffusion_config_or_none", lambda: None)
    warning = mocker.patch.object(flash_h3.logger, "warning_once")
    impl = MiniMaxH3FlashAttentionImpl(
        num_heads=56,
        head_size=128,
        softmax_scale=128**-0.5,
        backend_kwargs={"rocm_h3_grouped_fmha": scenario != "not_requested"},
    )
    assert impl.rocm_h3_grouped_fmha is (scenario == "usable")
    if reason is None:
        warning.assert_not_called()
    else:
        warning.assert_called_once()
        assert reason in warning.call_args.args[1]


def test_h3_grouped_bound_provenance(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "test")
    cpu = torch.device("cpu")
    owned = [0, 37750, 37760]
    with torch.inference_mode():
        bound = packed_cu_seqlens(owned, cpu)
        assert has_packed_fmha_bounds(bound, 37750)
        assert not has_packed_fmha_bounds(bound, 37749)
        assert not has_packed_fmha_bounds(bound.clone(), 37750)
        owned[1] = 1
        assert bound[1] == 37750
        bound.add_(1).sub_(1)
        assert not has_packed_fmha_bounds(bound, 37750)
    assert not has_packed_fmha_bounds(packed_cu_seqlens([0, 37752, 37760], cpu), 37752)


@pytest.mark.parametrize(
    "scenario",
    [
        "grouped",
        "declined",
        "separate_k",
        "unmarked",
        "mutable",
        "stale",
        "wrong_max",
        "mask",
        "vdn",
        "bias",
        "protected",
    ],
)
def test_h3_grouped_fmha_dispatch(monkeypatch, mocker, scenario):
    packet = torch.randn(1, 16, 3, 2, 4)
    q, k, v = packet.unbind(dim=2)
    assert not q.is_contiguous()
    monkeypatch.setattr(torch.version, "hip", "test")
    cut = 37750
    bounds = packed_cu_seqlens([0, cut, 37760], torch.device("cpu"))
    if scenario == "mutable":
        bounds = bounds.clone()
    if scenario == "stale":
        bounds.add_(1).sub_(1)
    if scenario == "wrong_max":
        cut -= 1
    # MiniMaxH3Attention always sends protected_kv_prefix; only a zero prefix may take the grouped path.
    extra = dict(
        cu_seqlens_q=bounds,
        cu_seqlens_k=bounds,
        max_seqlen_q=cut,
        max_seqlen_k=cut,
        valid_kv_length=cut,
        protected_kv_prefix=4 if scenario == "protected" else 0,
    )
    if scenario == "vdn":
        extra["vdn_window"] = object()
    if scenario == "bias":
        extra["attn_bias"] = torch.tensor(1)
    mask = torch.ones(1, 16, dtype=torch.bool) if scenario == "mask" else None
    if scenario != "unmarked":
        extra["minimax_h3_grouped_fmha"] = True
        extra["accepts_strided_ulysses_qkv"] = True
    if scenario == "separate_k":
        extra["cu_seqlens_k"] = bounds.clone()

    sentinel = torch.zeros_like(q)
    grouped = mocker.Mock(return_value=sentinel if scenario == "grouped" else None)
    monkeypatch.setattr(rocm_h3_fmha, "try_grouped_fmha", grouped)
    original = mocker.Mock(return_value=q.reshape(16, 2, 4))
    monkeypatch.setattr(fa, "HAS_FLASH_ATTN", True)
    monkeypatch.setattr(fa, "flash_attn_varlen_func", original)
    impl = MiniMaxH3FlashAttentionImpl(num_heads=2, head_size=4, softmax_scale=0.5, causal=False)
    impl.rocm_h3_grouped_fmha = True
    out = impl.forward_hip(q, k, v, AttentionMetadata(extra=extra, attn_mask=mask))
    if scenario == "grouped":
        assert out is sentinel
        original.assert_not_called()
    else:
        original.assert_called_once()
        torch.testing.assert_close(out, q)
        if scenario != "unmarked":
            assert all(original.call_args.kwargs[name].is_contiguous() for name in ("q", "k", "v"))
    assert grouped.call_count == int(scenario in ("grouped", "declined"))


@pytest.mark.parametrize("scenario", ["fp8", "piecewise", "incomplete"])
def test_h3_keeps_specialized_flash_semantics(monkeypatch, mocker, scenario):
    monkeypatch.setattr(torch.version, "hip", "test")
    cut = 37750
    cu = packed_cu_seqlens([0, cut, 37760], torch.device("cpu"))
    extra = dict(
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=cut,
        max_seqlen_k=cut,
        valid_kv_length=cut,
        minimax_h3_grouped_fmha=True,
        accepts_strided_ulysses_qkv=True,
    )
    if scenario == "fp8":
        extra["kv_cache_dtype"] = "fp8"
    if scenario == "incomplete":
        del extra["cu_seqlens_k"]
    metadata = AttentionMetadata(extra=extra, full_attn_spans=[[(0, 16)]] if scenario == "piecewise" else None)
    q, k, v = torch.randn(1, 16, 3, 2, 4).unbind(dim=2)
    fallback = mocker.Mock(return_value=q)
    monkeypatch.setattr(flash_attn.FlashAttentionImpl, "forward_hip", fallback)
    grouped = mocker.Mock(
        side_effect=AssertionError("specialized FlashAttention semantics use the inherited implementation")
    )
    monkeypatch.setattr(rocm_h3_fmha, "try_grouped_fmha", grouped)
    impl = MiniMaxH3FlashAttentionImpl(num_heads=2, head_size=4, softmax_scale=0.5)
    impl.rocm_h3_grouped_fmha = True
    assert impl.forward_hip(q, k, v, metadata) is q
    fallback.assert_called_once()
    assert fallback.call_args.args[-1] is metadata
    assert all(t.is_contiguous() for t in fallback.call_args.args[:3])
    grouped.assert_not_called()
