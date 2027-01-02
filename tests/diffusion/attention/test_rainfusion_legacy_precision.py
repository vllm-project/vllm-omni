# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_omni.diffusion.attention.backends import rainfusion_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.rainfusion_attn import (
    RainFusionAttentionImpl,
    RainFusionConfig,
    RainFusionPlan,
)
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "kv_dtype,expected",
    [(None, torch.float16), ("float", torch.float16), ("bf16", torch.bfloat16)],
)
def test_legacy_sparse_fp16_preserves_input_dtype(monkeypatch, kv_dtype, expected):
    impl = RainFusionAttentionImpl(
        num_heads=2,
        head_size=128,
        softmax_scale=0.125,
        qkv_layout="BSND",
        backend_kwargs={"sparsity": 0.8},
    )
    assert impl.rainfusion.parallel is None
    plan = RainFusionPlan(prefix_len=6, used_len=14, latent_shape=[2, 2, 2])
    monkeypatch.setattr(impl, "_resolve_plan", lambda metadata: plan)
    metadata = AttentionMetadata(extra={} if kv_dtype is None else {"kv_cache_dtype": kv_dtype})

    def sparse_attention(q, k, v, **kwargs):
        assert (q.dtype, k.dtype, v.dtype) == (expected, expected, expected)
        assert kwargs["precision"] == "bf16"
        return q.clone()

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=sparse_attention))
    q = torch.full((1, 14, 2, 128), 1.003, dtype=torch.float16)
    output = impl.forward_npu(q, q, q, metadata)
    assert output.dtype == q.dtype
    torch.testing.assert_close(output, q.to(expected).to(q.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("sparse_type", [None, "rf_v2", "rf_v3"])
def test_rainfusion_algorithm_roundtrip(sparse_type):
    block = {"sparse_type": sparse_type} if sparse_type else {}
    config = AttentionConfig(default={"backend": "RAINFUSION_ATTN", "block_sparse": block})
    spec = AttentionConfig(**asdict(config)).default
    assert spec.block_sparse.sparse_type == sparse_type
    kwargs = spec.backend_kwargs()
    assert "inner_precise" not in kwargs
    assert kwargs.get("sparse_type") == sparse_type
    expected_sparse_type = sparse_type or rainfusion_attn._default_sparse_type()
    assert RainFusionConfig.from_backend_kwargs(kwargs).sparse_type == expected_sparse_type


@pytest.mark.parametrize(
    "device_name,probe_result,expected",
    [
        ("A2", True, "rf_v3"),
        ("A3", True, "rf_v3"),
        ("A5", False, "rf_v2"),
        ("Duo", None, "rf_v2"),
        ("UNDEFINED", None, "rf_v2"),
    ],
)
def test_default_sparse_type_probes_confirmed_a2_a3_only(monkeypatch, device_name, probe_result, expected):
    npu_device = SimpleNamespace(A2="A2", A3="A3", A5="A5")
    platform = SimpleNamespace(NPUDevice=npu_device, get_npu_device=lambda: device_name)
    mindiesd = SimpleNamespace(utils=SimpleNamespace(get_platform=platform))
    monkeypatch.setitem(sys.modules, "mindiesd", mindiesd)
    monkeypatch.setitem(sys.modules, "mindiesd.utils", mindiesd.utils)
    monkeypatch.setitem(sys.modules, "mindiesd.utils.get_platform", platform)
    assert rainfusion_attn._probe_rf_v3_device() is probe_result
    assert rainfusion_attn._default_sparse_type() == expected


@pytest.mark.parametrize(
    "platform_module",
    [
        pytest.param(SimpleNamespace(), id="missing-symbols"),
        pytest.param(
            SimpleNamespace(
                NPUDevice=SimpleNamespace(A2="A2", A3="A3", A5="A5"),
                get_npu_device=lambda: (_ for _ in ()).throw(RuntimeError("npU query failed")),
            ),
            id="query-error",
        ),
    ],
)
def test_default_sparse_type_falls_back_when_probe_unavailable(monkeypatch, platform_module):
    mindiesd = SimpleNamespace(utils=SimpleNamespace(get_platform=platform_module))
    monkeypatch.setitem(sys.modules, "mindiesd", mindiesd)
    monkeypatch.setitem(sys.modules, "mindiesd.utils", mindiesd.utils)
    monkeypatch.setitem(sys.modules, "mindiesd.utils.get_platform", platform_module)
    assert rainfusion_attn._probe_rf_v3_device() is None
    assert rainfusion_attn._default_sparse_type() == "rf_v2"
    assert RainFusionConfig.from_backend_kwargs({}).sparse_type == "rf_v2"


@pytest.mark.parametrize("probe,expected", [(True, "rf_v3"), (False, "rf_v2"), (None, "rf_v2")])
def test_sparse_type_default_and_dataclass_stay_consistent(monkeypatch, probe, expected):
    monkeypatch.setattr(rainfusion_attn, "_probe_rf_v3_device", lambda: probe)
    assert RainFusionConfig.from_backend_kwargs({}).sparse_type == expected
    assert RainFusionConfig(sparsity=0.8).sparse_type == expected


@pytest.mark.parametrize("sparse_type", ["rf_v2", "rf_v3"])
def test_explicit_sparse_type_skips_device_probe(monkeypatch, sparse_type):
    def unexpected_probe():
        raise AssertionError("explicit sparse_type must not probe the device")

    monkeypatch.setattr(rainfusion_attn, "_probe_rf_v3_device", unexpected_probe)
    assert RainFusionConfig.from_backend_kwargs({"sparse_type": sparse_type}).sparse_type == sparse_type
    assert RainFusionConfig(sparse_type=sparse_type).sparse_type == sparse_type


def test_explicit_none_sparse_type_uses_device_default(monkeypatch):
    monkeypatch.setattr(rainfusion_attn, "_probe_rf_v3_device", lambda: True)
    assert RainFusionConfig.from_backend_kwargs({"sparse_type": None}).sparse_type == "rf_v3"


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf")])
def test_sparsity_rejects_booleans_and_nonfinite_values(value):
    with pytest.raises(ValueError, match="sparsity"):
        AttentionSpec(backend="RAINFUSION_ATTN", block_sparse={"sparsity": value})


def test_grouped_precision_is_internal():
    spec = AttentionSpec(backend="RAINFUSION_ATTN", block_sparse={"precision": "mix"})
    assert "inner_precise" not in asdict(spec.block_sparse)
    with pytest.raises((TypeError, ValueError), match="inner_precise"):
        AttentionSpec(backend="RAINFUSION_ATTN", block_sparse={"precision": "mix", "inner_precise": 6})


@pytest.mark.parametrize("backend", [None, "cann"])
def test_mix_precision_reaches_single_output_h3_path(monkeypatch, backend):
    spec = AttentionSpec(backend="RAINFUSION_ATTN", block_sparse={"precision": "mix", "bsa_backend": backend})
    impl = RainFusionAttentionImpl(
        num_heads=2, head_size=128, softmax_scale=128**-0.5, qkv_layout="BSND", backend_kwargs=spec.backend_kwargs()
    )
    plan = RainFusionPlan(used_len=128, video_spans=[{"start": 0, "latent_shape": [2, 8, 8]}])
    q = torch.zeros((1, 128, 2, 128), dtype=torch.bfloat16)
    calls = []

    def sparse_attention(
        q,
        k,
        v,
        *,
        precision,
        video_spans,
        sparse_type,
        inner_precise,
        bsa_backend=None,
        return_lse=False,
        num_key_value_heads=None,
        **kwargs,
    ):
        assert not return_lse and num_key_value_heads is None
        assert video_spans == plan.video_spans
        calls.append((precision, sparse_type, inner_precise, bsa_backend))
        return q

    monkeypatch.setattr(impl, "_resolve_plan", lambda metadata: plan)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=sparse_attention))
    monkeypatch.setattr(rainfusion_attn, "_mindiesd_supports_precision", lambda: True)
    assert impl.forward_npu(q, q, q) is not None
    assert calls == [("mix", "rf_v3", 4, backend)]
    with pytest.raises(ValueError, match="identical"):
        impl.forward_npu(q, q[:, :, :1], q[:, :, :1])


@pytest.mark.parametrize("use_spans", [False, True])
def test_shared_dispatch_preserves_strict_sdk_and_padding(monkeypatch, use_spans):
    """Neither legacy layout should receive GQA, LSE or sink options."""
    impl = RainFusionAttentionImpl(
        num_heads=8,
        head_size=128,
        softmax_scale=0.125,
        qkv_layout="BSND",
        backend_kwargs={"sparsity": 0.8, "sparse_type": "rf_v2"},
    )
    spans = [{"start": 6, "latent_shape": [2, 2, 2]}]
    plan = RainFusionPlan(14, video_spans=spans) if use_spans else RainFusionPlan(14, 6, [2, 2, 2])
    monkeypatch.setattr(impl, "_resolve_plan", lambda metadata: plan)
    q = torch.randn(1, 17, 2, 128, dtype=torch.bfloat16)

    def legacy(
        q,
        k,
        v,
        *,
        input_layout,
        head_num,
        scale,
        precision,
        inner_precise,
        block_size,
        sparsity,
        sparse_type,
        video_spans=None,
        txt_len=None,
        latent_shape_q=None,
        latent_shape_k=None,
    ):
        assert (input_layout, head_num, scale, precision, inner_precise) == ("BSND", 2, 0.125, "bf16", 0)
        assert (block_size, sparsity, sparse_type) == (128, 0.8, "rf_v2")
        assert q.shape == k.shape == v.shape == (1, 14, 2, 128)
        assert (video_spans, txt_len, latent_shape_q, latent_shape_k) == (
            plan.video_spans,
            plan.prefix_len,
            plan.latent_shape,
            plan.latent_shape,
        )
        return -q

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=legacy))
    with patch.object(rainfusion_attn, "rainfusion_attention", wraps=rainfusion_attn.rainfusion_attention) as dispatch:
        out = impl.forward_npu(q, q, q)
        dispatch.assert_called_once()
    torch.testing.assert_close(out[:, :14], -q[:, :14], rtol=0, atol=0)
    torch.testing.assert_close(out[:, 14:], q[:, 14:], rtol=0, atol=0)


def test_shared_grouped_rejects_implicit_precision(monkeypatch):
    def partial(q, k, v, *, num_key_value_heads, return_lse, **kwargs):
        pytest.fail("An SDK that can silently ignore the selected mode must not be called")

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=partial))
    cfg = RainFusionConfig(precision="mix", inner_precise=6, sparse_type="rf_v3")
    q = torch.zeros((1, 128, 8, 128), dtype=torch.bfloat16)
    k = q[:, :, :1]
    with pytest.raises(RuntimeError, match="inner_precise"):
        rainfusion_attn.rainfusion_attention(q, k, k, config=cfg, plan=RainFusionPlan(128), return_lse=True)


@pytest.mark.parametrize("precision, mode", [("bf16", 0), ("mix", 6)])
def test_shared_grouped_local_heads_and_lse(monkeypatch, precision, mode):
    q = torch.zeros((1, 257, 16, 128), dtype=torch.bfloat16)
    k = q[:, :, :2]
    options: dict[str, object] = {"precision": precision, "sparsity": 0.0}
    spec = AttentionSpec(backend="RAINFUSION_ATTN", block_sparse=options)
    config = RainFusionConfig.from_gqa_spec(spec)
    assert "inner_precise" not in spec.backend_kwargs()
    assert spec.block_sparse.bsa_backend is None
    plan = RainFusionPlan(257)

    def sparse_attention(
        q,
        k,
        v,
        *,
        sparse_type,
        video_spans,
        num_key_value_heads,
        return_lse,
        precision,
        inner_precise,
        **kwargs,
    ):
        assert return_lse and num_key_value_heads == k.shape[2] == 2
        assert kwargs["head_num"] == 16 and video_spans is None
        assert sparse_type == ("rf_v2" if mode == 0 else "rf_v3") and "bsa_backend" not in kwargs
        assert precision == config.precision and inner_precise == mode
        assert kwargs["sparsity"] == 0 and "learnable_sink" not in kwargs
        return q, torch.full((1, 16, 257), 3.0)

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=sparse_attention))
    out, lse = rainfusion_attn.rainfusion_attention(q, k, k, config=config, plan=plan, return_lse=True)
    assert out is q and torch.equal(lse, torch.full_like(lse, 3.0))
    with pytest.raises(ValueError, match="divisible"):
        rainfusion_attn.rainfusion_attention(q[:, :, :15], k, k, config=config, plan=plan, return_lse=True)
    with pytest.raises(ValueError, match="identical"):
        rainfusion_attn.rainfusion_attention(q, k, k, config=RainFusionConfig(), plan=plan)


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, ("rf_v2", None, 0)),
        ({"sparse_type": "rf_v3"}, ("rf_v3", None, 0)),
        ({"sparse_type": "rf_v2"}, ("rf_v2", None, 0)),
        ({"precision": "mix"}, ("rf_v3", None, 6)),
    ],
)
def test_grouped_config_defaults_are_local_to_the_grouped_route(options, expected):
    spec = AttentionSpec(backend="RAINFUSION_ATTN", block_sparse=options)
    cfg = RainFusionConfig.from_gqa_spec(spec)
    assert (cfg.sparse_type, cfg.bsa_backend, cfg.inner_precise) == expected
    assert cfg.sparsity == 0.8
    if not options:
        assert RainFusionConfig.from_backend_kwargs(spec.backend_kwargs()) == RainFusionConfig(sparsity=0.8)


@pytest.mark.parametrize(
    "options",
    [
        {"sparse_type": "rf_v2", "precision": "mix"},
        {"sparse_type": "rf_v2", "bsa_backend": "cann"},
        {"sparse_type": "rf_v3", "bsa_backend": "cann"},
        {"parallel": {}},
        {"skip_layers": [1]},
        {"precision": "fp16"},
        {"sparsity": 1.0},
    ],
)
def test_grouped_config_rejects_unsupported_options(options):
    spec = AttentionSpec(backend="RAINFUSION_ATTN", block_sparse=options)
    with pytest.raises(ValueError):
        RainFusionConfig.from_gqa_spec(spec)


@pytest.mark.parametrize("sparse_type", ["rf_v2", "rf_v3"])
@pytest.mark.parametrize("p,images", [(0.0, False), (0.8, False), (0.8, True), (0.0, True)])
def test_grouped_reference_spans_and_dense_execution(monkeypatch, sparse_type, p, images):
    spec = AttentionSpec(
        backend="RAINFUSION_ATTN", block_sparse={"sparse_type": sparse_type, "sparsity": p, "image_sparsity": 0.5}
    )
    cfg = RainFusionConfig.from_gqa_spec(spec)
    video = [{"start": 0, "latent_shape": [4, 8, 16]}] if p or images else None
    image = [{"start": 512, "latent_shape": [16, 16]}] if images else None
    plan = RainFusionPlan(771, video_spans=video, image_spans=image)
    q = torch.empty(1, plan.used_len, 8, 128, dtype=torch.bfloat16)
    k = q[:, :, :1]
    omitted = object()

    def sparse_attention(
        query,
        key,
        value,
        *,
        sparse_type,
        precision,
        inner_precise,
        num_key_value_heads,
        return_lse,
        input_layout,
        head_num,
        sparsity,
        video_spans,
        bsa_backend=omitted,
        image_spans=omitted,
        image_sparsity=omitted,
    ):
        assert query is q and key is value is k
        assert (sparse_type, precision, inner_precise, sparsity) == (cfg.sparse_type, "bf16", 0, p)
        assert (input_layout, head_num, num_key_value_heads) == ("BSND", 8, 1)
        assert bsa_backend is omitted
        assert video_spans is video and return_lse
        assert (image_spans, image_sparsity) == ((image, 0.5) if images else (omitted, omitted))
        return query, torch.zeros(1, 8, plan.used_len)

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=sparse_attention))
    rainfusion_attn.require_gqa_api(cfg)
    out, lse = rainfusion_attn.rainfusion_attention(q, k, k, config=cfg, plan=plan, return_lse=True)
    assert out is q and lse.shape == (1, 8, 771)


def test_grouped_output_only_uses_actual_heads_and_checks_opt_in_features(monkeypatch):
    spec = AttentionSpec(backend="RAINFUSION_ATTN", block_sparse={"sparse_type": "rf_v2", "sparsity": 0})
    cfg = RainFusionConfig.from_gqa_spec(spec)
    q = torch.empty(1, 128, 16, 128, dtype=torch.bfloat16)
    k = q[:, :, :2]

    def sparse_attention(
        query,
        key,
        value,
        *,
        sparse_type,
        precision,
        inner_precise,
        num_key_value_heads,
        input_layout,
        head_num,
        sparsity,
        video_spans,
    ):
        assert num_key_value_heads == 2 and head_num == 16
        assert video_spans is None and sparsity == 0 and key is value is k
        return query

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(sparse_attention=sparse_attention))
    assert rainfusion_attn.rainfusion_attention(q, k, k, config=cfg, plan=RainFusionPlan(128)) is q
    with pytest.raises(RuntimeError, match="return_lse"):
        rainfusion_attn.require_gqa_api(cfg)
