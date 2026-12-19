# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU/mocked tests for Intel XPU Ring SP dispatch through DeepSymm."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.attention import layer as layer_mod
from vllm_omni.diffusion.attention.backends import ring_pytorch_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.ring import xpu_ring_attn
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend
from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention
from vllm_omni.diffusion.attention.parallel.ring import RingParallelAttention
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, SageAttnSpec
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def reset_compiler_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _sp_group(world: int = 2, rank: int = 0) -> SimpleNamespace:
    return SimpleNamespace(ring_group=object(), ring_world_size=world, ring_rank=rank)


def _install_fake_deepsymm(monkeypatch: pytest.MonkeyPatch, forward: Any) -> types.ModuleType:
    ring_module = types.ModuleType("deep_symm.ring_attn")
    setattr(ring_module, "ring_attn_ipc_forward", forward)
    parent = types.ModuleType("deep_symm")
    setattr(parent, "ring_attn", ring_module)
    native_module = types.ModuleType("deep_symm._C")
    for symbol in xpu_ring_attn._DEEPSYMM_NATIVE_RING_SYMBOLS:
        setattr(native_module, symbol, object())
    setattr(parent, "_C", native_module)
    monkeypatch.setitem(sys.modules, "deep_symm", parent)
    monkeypatch.setitem(sys.modules, "deep_symm.ring_attn", ring_module)
    monkeypatch.setitem(sys.modules, "deep_symm._C", native_module)
    return parent


@pytest.fixture
def xpu_ring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xpu_ring_attn, "is_xpu_ring_tensor", lambda _tensor: True)
    monkeypatch.setattr(xpu_ring_attn, "is_xe3p_xpu_ring", lambda: True)


def test_ring_precision_mapping_and_sage_options():
    spec = AttentionSpec(
        backend="SAGE_ATTN",
        sage=SageAttnSpec(qk_rotation="rh128", smooth_v=False, rotation_seed=7),
    )

    sage_config = xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN",
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    assert sage_config == xpu_ring_attn.DeepsymmRingConfig(
        precision="mxfp8",
        smooth_v=False,
        qk_rotation="rh128",
        rotation_seed=7,
    )

    dense_config = xpu_ring_attn.resolve_deepsymm_ring_config("FLASH_ATTN")
    assert dense_config == xpu_ring_attn.DeepsymmRingConfig(precision="bf16")
    assert xpu_ring_attn.resolve_deepsymm_precision("sdpa") == "bf16"


@pytest.mark.parametrize(
    ("variant", "hmt", "expected_precision"),
    [
        ("hybrid", False, "fp8_mixed"),
        ("hybrid", True, "fp8_mixed_hmt"),
        ("pure", False, "mxfp4"),
        ("pure", True, "mxfp4_hmt"),
        ("phhybrid", False, "phhybrid"),
        ("phhybrid", True, "phhybrid"),
    ],
)
def test_ring_sage_attn3_precision_mapping(variant, hmt, expected_precision):
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant=variant, hmt=hmt),
    )

    config = xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN_3",
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    expected_hmt = hmt if variant == "phhybrid" else False
    assert config == xpu_ring_attn.DeepsymmRingConfig(precision=expected_precision, hmt=expected_hmt)
    fallback = xpu_ring_attn.resolve_deepsymm_ring_config("SAGE_ATTN_3", attn_spec=spec)
    assert fallback.precision == expected_precision
    assert fallback.hmt is expected_hmt
    assert xpu_ring_attn.resolve_deepsymm_precision("SAGE_ATTN_3", hmt=hmt, variant=variant) == expected_precision


def test_ring_sage_attn3_backend_kwargs_override_spec_and_defaults():
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant="hybrid", hmt=False),
    )
    config = xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN_3",
        backend_kwargs={"sage_variant": "HYBRID", "sage_hmt": True},
        attn_spec=spec,
    )
    assert config.precision == "fp8_mixed_hmt"
    assert xpu_ring_attn.resolve_deepsymm_ring_config("SAGE_ATTN_3").precision == "fp8_mixed"


def test_ring_sage_attn3_pure_config_resolution_and_bf16_scores():
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant="pure", hmt=False, bf16_scores=True),
    )
    config = xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN_3",
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    assert config == xpu_ring_attn.DeepsymmRingConfig(precision="mxfp4")

    override = xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN_3",
        backend_kwargs={"sage_variant": "PURE", "sage_hmt": True, "sage_bf16_scores": False},
        attn_spec=spec,
    )
    assert override.precision == "mxfp4_hmt"


def test_ring_sage_attn3_phhybrid_config_resolution_from_spec_and_defaults():
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(
            variant="phhybrid",
            hmt=True,
            bf16_scores=True,
            outlier_heads=2,
            main_head_method="v3_hybrid",
            outlier_mode="k",
            fallback_backend="mxfp8",
            qk_rotation="auto",
            smooth_v=False,
            rotation_seed=17,
        ),
    )
    expected = xpu_ring_attn.DeepsymmRingConfig(
        precision="phhybrid",
        outlier_heads=2,
        main_head_method="v3_hybrid",
        outlier_mode="k",
        fallback_backend="mxfp8",
        fallback_qk_rotation="rh128",
        fallback_smooth_v=False,
        fallback_rotation_seed=17,
        hmt=True,
    )
    assert (
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs=spec.backend_kwargs(),
            attn_spec=spec,
        )
        == expected
    )
    assert xpu_ring_attn.resolve_deepsymm_ring_config("SAGE_ATTN_3", attn_spec=spec) == expected
    assert xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN_3",
        backend_kwargs={"sage_variant": "phhybrid"},
    ) == xpu_ring_attn.DeepsymmRingConfig(precision="phhybrid")


def test_ring_sage_attn3_phhybrid_backend_kwargs_override_spec():
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant="phhybrid", hmt=False),
    )
    config = xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN_3",
        backend_kwargs={
            "sage_variant": "PHHYBRID",
            "sage_hmt": True,
            "sage_outlier_heads": 3,
            "sage_main_head_method": "V3_PURE",
            "sage_outlier_mode": "K",
            "sage_fallback_backend": "MXFP8",
            "sage_qk_rotation": "NONE",
            "sage_smooth_v": False,
            "sage_rotation_seed": 9,
        },
        attn_spec=spec,
    )
    assert config == xpu_ring_attn.DeepsymmRingConfig(
        precision="phhybrid",
        outlier_heads=3,
        main_head_method="v3_pure",
        outlier_mode="k",
        fallback_backend="mxfp8",
        fallback_qk_rotation="none",
        fallback_smooth_v=False,
        fallback_rotation_seed=9,
        hmt=True,
    )


@pytest.mark.parametrize(
    ("qk_rotation", "expected"),
    [("auto", "rh128"), ("RH128", "rh128"), ("none", "none")],
)
def test_ring_sage_attn3_phhybrid_qk_rotation_mapping(qk_rotation, expected):
    config = xpu_ring_attn.resolve_deepsymm_ring_config(
        "SAGE_ATTN_3",
        backend_kwargs={"sage_variant": "phhybrid", "sage_qk_rotation": qk_rotation},
    )
    assert config.fallback_qk_rotation == expected


def test_ring_sage_attn3_rejects_non_bool_bf16_scores():
    with pytest.raises(ValueError, match="sage_bf16_scores must be a boolean"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "pure", "sage_bf16_scores": 1},
        )
    with pytest.raises(ValueError, match="sage_bf16_scores must be a boolean"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_bf16_scores": 1},
        )
    spec = SimpleNamespace(sage=SimpleNamespace(variant="phhybrid", hmt=False, bf16_scores=1))
    with pytest.raises(ValueError, match="sage_bf16_scores must be a boolean"):
        xpu_ring_attn.resolve_deepsymm_ring_config("SAGE_ATTN_3", attn_spec=spec)


@pytest.mark.parametrize("variant", ["invalid", 123])
def test_ring_sage_attn3_rejects_unsupported_variants(variant):
    with pytest.raises(ValueError, match="unsupported sage_variant"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": variant},
        )


def test_ring_sage_attn3_rejects_unsupported_spec_variant():
    spec = SimpleNamespace(sage=SimpleNamespace(variant="invalid", hmt=False))
    with pytest.raises(ValueError, match="unsupported sage_variant"):
        xpu_ring_attn.resolve_deepsymm_ring_config("SAGE_ATTN_3", attn_spec=spec)


@pytest.mark.parametrize("hmt", ["true", 1, None])
def test_ring_sage_attn3_rejects_non_bool_hmt(hmt):
    with pytest.raises(ValueError, match="sage_hmt must be a boolean"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_hmt": hmt},
        )


@pytest.mark.parametrize("outlier_mode", ["q", "qk", "q+k", "", 1, None])
def test_ring_sage_attn3_phhybrid_rejects_unsupported_outlier_mode(outlier_mode):
    with pytest.raises(ValueError, match="sage_outlier_mode must be 'k'"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_outlier_mode": outlier_mode},
        )


@pytest.mark.parametrize("main_head_method", ["fp16", "", 1, None])
def test_ring_sage_attn3_phhybrid_rejects_invalid_main_head_method(main_head_method):
    with pytest.raises(ValueError, match="sage_main_head_method"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_main_head_method": main_head_method},
        )


@pytest.mark.parametrize("fallback_backend", ["fp8", "", 1, None])
def test_ring_sage_attn3_phhybrid_rejects_invalid_fallback_backend(fallback_backend):
    with pytest.raises(ValueError, match="sage_fallback_backend"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_fallback_backend": fallback_backend},
        )


@pytest.mark.parametrize("qk_rotation", ["fp8", "", 1, None])
def test_ring_sage_attn3_phhybrid_rejects_invalid_qk_rotation(qk_rotation):
    with pytest.raises(ValueError, match="sage_qk_rotation"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_qk_rotation": qk_rotation},
        )


@pytest.mark.parametrize("outlier_heads", [-1, True, 1.5, "1", None])
def test_ring_sage_attn3_phhybrid_rejects_invalid_outlier_heads(outlier_heads):
    with pytest.raises(ValueError, match="sage_outlier_heads"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_outlier_heads": outlier_heads},
        )


@pytest.mark.parametrize("smooth_v", [1, "true", None])
def test_ring_sage_attn3_phhybrid_rejects_invalid_smooth_v(smooth_v):
    with pytest.raises(ValueError, match="sage_smooth_v"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_smooth_v": smooth_v},
        )


@pytest.mark.parametrize("rotation_seed", ["42", 1.5, True, None])
def test_ring_sage_attn3_phhybrid_rejects_invalid_rotation_seed(rotation_seed):
    with pytest.raises(ValueError, match="sage_rotation_seed"):
        xpu_ring_attn.resolve_deepsymm_ring_config(
            "SAGE_ATTN_3",
            backend_kwargs={"sage_variant": "phhybrid", "sage_rotation_seed": rotation_seed},
        )


def test_attention_passes_sage_kwargs_and_spec_to_ring_runner(monkeypatch):
    spec = AttentionSpec(
        backend="SAGE_ATTN",
        sage=SageAttnSpec(qk_rotation="none", smooth_v=False, rotation_seed=9),
    )
    config = SimpleNamespace(
        diffusion_attention_config=AttentionConfig(default=spec),
        parallel_config=SimpleNamespace(ring_degree=2),
        diffusion_kv_cache_dtype=None,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
    )
    sp_group = _sp_group()
    monkeypatch.setattr(
        layer_mod,
        "get_attn_backend_for_role",
        lambda **kwargs: (SDPABackend, kwargs["attention_config"].default),
    )
    monkeypatch.setattr(layer_mod, "build_parallel_attention_strategy", lambda **kwargs: NoParallelAttention())
    monkeypatch.setattr(layer_mod, "get_sp_group", lambda: sp_group)

    with set_current_diffusion_config(config):
        attention = layer_mod.Attention(num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5)

    runner = attention.ring_runner
    assert runner is not None
    assert runner.backend_kwargs["sage_qk_rotation"] == "none"
    assert runner.backend_kwargs["sage_smooth_v"] is False
    assert runner.backend_kwargs["sage_rotation_seed"] == 9
    assert runner.attn_spec is spec


@pytest.mark.parametrize(
    ("variant", "hmt", "bf16_scores", "expected_kwargs"),
    [
        ("hybrid", True, False, {"sage_variant": "hybrid", "sage_hmt": True}),
        (
            "pure",
            True,
            True,
            {"sage_variant": "pure", "sage_hmt": True, "sage_bf16_scores": True},
        ),
        (
            "phhybrid",
            True,
            True,
            {
                "sage_variant": "phhybrid",
                "sage_hmt": True,
                "sage_bf16_scores": True,
                "sage_outlier_heads": 1,
                "sage_main_head_method": "fp8",
                "sage_outlier_mode": "k",
                "sage_fallback_backend": "bf16",
                "sage_qk_rotation": "auto",
                "sage_smooth_v": True,
                "sage_rotation_seed": 42,
            },
        ),
    ],
)
def test_attention_passes_sage_attn3_spec_to_ring_runner(monkeypatch, variant, hmt, bf16_scores, expected_kwargs):
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant=variant, hmt=hmt, bf16_scores=bf16_scores),
    )
    config = SimpleNamespace(
        diffusion_attention_config=AttentionConfig(default=spec),
        parallel_config=SimpleNamespace(ring_degree=2),
        diffusion_kv_cache_dtype=None,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
    )
    sp_group = _sp_group()
    monkeypatch.setattr(
        layer_mod,
        "get_attn_backend_for_role",
        lambda **kwargs: (SDPABackend, kwargs["attention_config"].default),
    )
    monkeypatch.setattr(layer_mod, "build_parallel_attention_strategy", lambda **kwargs: NoParallelAttention())
    monkeypatch.setattr(layer_mod, "get_sp_group", lambda: sp_group)

    with set_current_diffusion_config(config):
        attention = layer_mod.Attention(num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5)

    runner = attention.ring_runner
    assert runner is not None
    assert runner.backend_kwargs == expected_kwargs
    assert runner.attn_spec is spec


@pytest.mark.parametrize(
    ("valid_kv_length", "local_kv_len", "world", "expected"),
    [
        (None, 4, 3, None),
        (1, 4, 3, [1, 0, 0]),
        (9, 4, 3, [4, 4, 1]),
        (12, 4, 3, [4, 4, 4]),
    ],
)
def test_derive_valid_kv_lens(valid_kv_length, local_kv_len, world, expected):
    assert xpu_ring_attn.derive_valid_kv_lens(valid_kv_length, local_kv_len, world) == expected


@pytest.mark.parametrize("valid_kv_length", [0, -1, 13, True, 1.5])
def test_derive_valid_kv_lens_rejects_invalid_values(valid_kv_length):
    with pytest.raises(ValueError, match="valid_kv_length"):
        xpu_ring_attn.derive_valid_kv_lens(valid_kv_length, 4, 3)


def _joint_folding_inputs(image_len: int = 4, joint_len: int = 3, world: int = 3):
    heads, head_dim = 2, 128
    local_keys, local_values = [], []
    for rank in range(world):
        base = 10 * rank
        rows = (base + torch.arange(image_len, dtype=torch.bfloat16)).view(1, image_len, 1, 1)
        key = rows.expand(1, image_len, heads, head_dim).clone()
        local_keys.append(key)
        local_values.append(key + 500)
    joint_rows = (100 + torch.arange(joint_len, dtype=torch.bfloat16)).view(1, joint_len, 1, 1)
    joint_key = joint_rows.expand(1, joint_len, heads, head_dim).clone()
    joint_value = joint_key + 900
    return local_keys, local_values, joint_key, joint_value


@pytest.mark.parametrize(("valid_kv_length", "expected_lens"), [(9, [7, 4, 1]), (None, [7, 4, 4])])
def test_front_joint_prefix_folding_exact_buffers_and_no_duplication(valid_kv_length, expected_lens):
    world = 3
    image_len, joint_len = 4, 3
    query_len = image_len + joint_len
    local_keys, local_values, joint_key, joint_value = _joint_folding_inputs(image_len, joint_len, world)

    padded_keys = []
    padded_values = []
    valid_lens_by_rank = []
    for rank in range(world):
        padded_key, padded_value, valid_lens = xpu_ring_attn.fold_front_joint_kv(
            key=local_keys[rank],
            value=local_values[rank],
            query_len=query_len,
            joint_key=joint_key,
            joint_value=joint_value,
            joint_strategy="front",
            valid_kv_length=valid_kv_length,
            ring_rank=rank,
            ring_world_size=world,
        )
        padded_keys.append(padded_key)
        padded_values.append(padded_value)
        valid_lens_by_rank.append(valid_lens)
        assert padded_key.shape == (1, query_len, 2, 128)
        assert padded_value.shape == (1, query_len, 2, 128)
        assert padded_key.is_contiguous() and padded_value.is_contiguous()

    assert all(lens == expected_lens for lens in valid_lens_by_rank)

    # Rank 0 carries local image rows plus the joint rows immediately after its valid image rows.
    image_valid_0 = min(image_len, valid_kv_length or image_len * world)
    torch.testing.assert_close(padded_keys[0][:, :image_valid_0], local_keys[0][:, :image_valid_0])
    torch.testing.assert_close(padded_keys[0][:, image_valid_0 : image_valid_0 + joint_len], joint_key)
    torch.testing.assert_close(
        padded_values[0][:, image_valid_0 : image_valid_0 + joint_len],
        joint_value,
    )
    assert not padded_keys[0][:, image_valid_0 + joint_len :].any()

    # Other ranks keep only their local valid image prefix and zero padding, with no joint copy.
    image_valid_1 = min(image_len, (valid_kv_length or image_len * world) - image_len)
    torch.testing.assert_close(padded_keys[1][:, :image_valid_1], local_keys[1][:, :image_valid_1])
    assert not padded_keys[1][:, image_valid_1:].any()

    image_valid_2 = min(image_len, (valid_kv_length or image_len * world) - 2 * image_len)
    torch.testing.assert_close(padded_keys[2][:, :image_valid_2], local_keys[2][:, :image_valid_2])
    assert not padded_keys[2][:, image_valid_2:].any()

    # Reassembling the valid global K/V sees the joint prefix exactly once.
    global_valid_k = torch.cat(
        [padded_keys[rank][:, : expected_lens[rank]] for rank in range(world)],
        dim=1,
    )
    expected_total = (valid_kv_length if valid_kv_length is not None else image_len * world) + joint_len
    assert global_valid_k.shape[1] == expected_total
    for joint_row in range(joint_len):
        matches = (global_valid_k[:, :, 0, 0] == joint_key[0, joint_row, 0, 0]).sum().item()
        assert matches == 1


def test_front_joint_prefix_folding_rejects_rear_and_bad_shapes():
    local_keys, local_values, joint_key, joint_value = _joint_folding_inputs()
    with pytest.raises(ValueError, match="joint_strategy='front'"):
        xpu_ring_attn.fold_front_joint_kv(
            key=local_keys[0],
            value=local_values[0],
            query_len=7,
            joint_key=joint_key,
            joint_value=joint_value,
            joint_strategy="rear",
            valid_kv_length=None,
            ring_rank=0,
            ring_world_size=3,
        )
    with pytest.raises(ValueError, match="local Q length"):
        xpu_ring_attn.fold_front_joint_kv(
            key=local_keys[0],
            value=local_values[0],
            query_len=6,
            joint_key=joint_key,
            joint_value=joint_value,
            joint_strategy="front",
            valid_kv_length=None,
            ring_rank=0,
            ring_world_size=3,
        )


@pytest.mark.parametrize("precision", ["mxfp8", "fp8_mixed", "fp8_mixed_hmt", "mxfp4", "mxfp4_hmt", "phhybrid"])
def test_deepsymm_call_receives_exact_folded_kv_and_valid_lengths(xpu_ring, precision):
    captured: dict[str, Any] = {}

    def fake_forward(**kwargs):
        captured.update(kwargs)
        return torch.full_like(kwargs["q"], 3.0)

    local_keys, local_values, joint_key, joint_value = _joint_folding_inputs()
    query = torch.zeros(1, 7, 2, 128, dtype=torch.bfloat16)
    for rank, expected_lens in ((0, [7, 4, 1]), (1, [7, 4, 1])):
        captured.clear()
        output = xpu_ring_attn.run_deepsymm_ring_attention(
            forward=fake_forward,
            process_group=None,
            query=query,
            key=local_keys[rank],
            value=local_values[rank],
            joint_key=joint_key,
            joint_value=joint_value,
            valid_kv_length=9,
            ring_rank=rank,
            ring_world_size=3,
            precision=precision,
            softmax_scale=128**-0.5,
            joint_strategy="front",
            joint_sharded=False,
            smooth_v=False,
            qk_rotation="none",
            rotation_seed=11,
        )
        assert output.shape == query.shape
        assert captured["precision"] == precision
        if precision == "mxfp8":
            assert captured["smooth_v"] is False
            assert captured["qk_rotation"] == "none"
            assert captured["rotation_seed"] == 11
        elif precision == "phhybrid":
            assert "smooth_v" not in captured
            assert "qk_rotation" not in captured
            assert "rotation_seed" not in captured
            assert captured["outlier_heads"] == 1
            assert captured["main_head_method"] == "fp8"
            assert captured["fp8_scale_mode"] == "per_head"
            assert captured["outlier_mode"] == "k"
            assert captured["fallback_backend"] == "bf16"
            assert captured["fallback_qk_rotation"] == "rh128"
            assert captured["fallback_rotation_seed"] == 42
            assert captured["fallback_smooth_v"] is True
            assert captured["hmt"] is False
        else:
            assert "smooth_v" not in captured
            assert "qk_rotation" not in captured
            assert "rotation_seed" not in captured
            assert "hmt" not in captured
        assert "bf16_scores" not in captured
        assert captured["causal"] is False
        assert captured["return_softmax_lse"] is False
        assert captured["joint_strategy"] == "front"
        assert "joint_tensor_key" not in captured
        assert "joint_tensor_value" not in captured
        assert captured["valid_kv_lens"] == expected_lens
        assert captured["k"].shape == (1, 7, 2, 128)
        if rank == 0:
            torch.testing.assert_close(captured["k"][:, :4], local_keys[0][:, :4])
            torch.testing.assert_close(captured["k"][:, 4:7], joint_key)
        else:
            torch.testing.assert_close(captured["k"][:, :4], local_keys[1][:, :4])
            assert not captured["k"][:, 4:].any()


def test_ring_sage_xpu_dispatches_mxfp8_and_forwards_sage_options(monkeypatch, xpu_ring):
    captured: dict[str, Any] = {}

    def fake_forward(**kwargs):
        captured.update(kwargs)
        return torch.full_like(kwargs["q"], 7.0)

    _install_fake_deepsymm(monkeypatch, fake_forward)
    sp_group = _sp_group(world=2, rank=0)
    spec = AttentionSpec(
        backend="SAGE_ATTN",
        sage=SageAttnSpec(qk_rotation="rh128", smooth_v=False, rotation_seed=17),
    )
    strategy = RingParallelAttention(
        sp_group,
        attn_backend_pref="SAGE_ATTN",
        attn_backend_explicit=True,
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    metadata = AttentionMetadata(extra={"valid_kv_length": 12})

    output = strategy.run_attention(query, key, value, metadata, softmax_scale=None, causal=False)

    assert output.shape == query.shape
    torch.testing.assert_close(output, torch.full_like(query, 7.0))
    assert captured["process_group"] is sp_group.ring_group
    assert captured["precision"] == "mxfp8"
    assert captured["smooth_v"] is False
    assert captured["qk_rotation"] == "rh128"
    assert captured["rotation_seed"] == 17
    assert captured["valid_kv_lens"] == [8, 4]
    assert captured["causal"] is False
    assert captured["return_softmax_lse"] is False
    assert "joint_tensor_key" not in captured
    assert "joint_tensor_value" not in captured


@pytest.mark.parametrize(
    ("variant", "hmt", "bf16_scores", "expected_precision"),
    [
        ("hybrid", False, False, "fp8_mixed"),
        ("hybrid", True, False, "fp8_mixed_hmt"),
        ("pure", False, False, "mxfp4"),
        ("pure", True, True, "mxfp4_hmt"),
    ],
)
def test_ring_sage_attn3_xpu_dispatches_variant(monkeypatch, xpu_ring, variant, hmt, bf16_scores, expected_precision):
    captured: dict[str, Any] = {}

    def fake_forward(**kwargs):
        captured.update(kwargs)
        return torch.full_like(kwargs["q"], 7.0)

    _install_fake_deepsymm(monkeypatch, fake_forward)
    sp_group = _sp_group(world=2, rank=0)
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant=variant, hmt=hmt, bf16_scores=bf16_scores),
    )
    strategy = RingParallelAttention(
        sp_group,
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=True,
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    metadata = AttentionMetadata(extra={"valid_kv_length": 12})

    output = strategy.run_attention(query, query, query, metadata, softmax_scale=None, causal=False)

    assert output.shape == query.shape
    assert captured["process_group"] is sp_group.ring_group
    assert captured["precision"] == expected_precision
    assert captured["valid_kv_lens"] == [8, 4]
    assert captured["causal"] is False
    assert captured["return_softmax_lse"] is False
    for unsupported_key in ("smooth_v", "qk_rotation", "rotation_seed", "hmt", "bf16_scores"):
        assert unsupported_key not in captured


def test_ring_sage_attn3_phhybrid_xpu_dispatches_exact_kwargs(monkeypatch, xpu_ring):
    captured: dict[str, Any] = {}

    def fake_forward(**kwargs):
        captured.update(kwargs)
        return torch.full_like(kwargs["q"], 5.0)

    _install_fake_deepsymm(monkeypatch, fake_forward)
    sp_group = _sp_group(world=2, rank=0)
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(
            variant="phhybrid",
            hmt=True,
            bf16_scores=True,
            outlier_heads=1,
            main_head_method="v3_hybrid",
            outlier_mode="k",
            fallback_backend="mxfp8",
            qk_rotation="auto",
            smooth_v=False,
            rotation_seed=17,
        ),
    )
    strategy = RingParallelAttention(
        sp_group,
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=True,
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    metadata = AttentionMetadata(extra={"valid_kv_length": 12})

    output = strategy.run_attention(query, query, query, metadata, softmax_scale=None, causal=False)

    assert output.shape == query.shape
    torch.testing.assert_close(output, torch.full_like(query, 5.0))
    assert captured["process_group"] is sp_group.ring_group
    assert captured["precision"] == "phhybrid"
    assert captured["valid_kv_lens"] == [8, 4]
    assert captured["outlier_heads"] == 1
    assert captured["main_head_method"] == "v3_hybrid"
    assert captured["fp8_scale_mode"] == "per_head"
    assert captured["outlier_mode"] == "k"
    assert captured["fallback_backend"] == "mxfp8"
    assert captured["fallback_qk_rotation"] == "rh128"
    assert captured["fallback_rotation_seed"] == 17
    assert captured["fallback_smooth_v"] is False
    assert captured["hmt"] is True
    for unsupported_key in ("bf16_scores", "smooth_v", "qk_rotation", "rotation_seed"):
        assert unsupported_key not in captured


@pytest.mark.parametrize(
    ("variant", "hmt", "expected_precision"),
    [
        ("hybrid", False, "fp8_mixed"),
        ("pure", False, "mxfp4"),
        ("pure", True, "mxfp4_hmt"),
        ("phhybrid", False, "phhybrid"),
        ("phhybrid", True, "phhybrid"),
    ],
)
def test_ring_sage_attn3_xpu_folds_front_joint_prefix(monkeypatch, xpu_ring, variant, hmt, expected_precision):
    captured: dict[str, Any] = {}

    def fake_forward(**kwargs):
        captured.update(kwargs)
        return torch.full_like(kwargs["q"], 4.0)

    _install_fake_deepsymm(monkeypatch, fake_forward)
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant=variant, hmt=hmt),
    )
    strategy = RingParallelAttention(
        _sp_group(world=3, rank=0),
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=True,
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    local_keys, local_values, joint_key, joint_value = _joint_folding_inputs(image_len=4, joint_len=3, world=3)
    image_query = torch.zeros(1, 4, 2, 128, dtype=torch.bfloat16)
    joint_query = torch.zeros(1, 3, 2, 128, dtype=torch.bfloat16)
    metadata = AttentionMetadata(
        joint_query=joint_query,
        joint_key=joint_key,
        joint_value=joint_value,
        joint_strategy="front",
        extra={"valid_kv_length": 9},
    )

    query, key, value, prepared_metadata, _ = strategy.pre_attention(
        image_query, local_keys[0], local_values[0], metadata
    )
    output = strategy.run_attention(query, key, value, prepared_metadata)

    assert output.shape == query.shape
    assert captured["precision"] == expected_precision
    assert captured["valid_kv_lens"] == [7, 4, 1]
    assert captured["k"].shape == (1, 7, 2, 128)
    torch.testing.assert_close(captured["k"][:, :4], local_keys[0][:, :4])
    torch.testing.assert_close(captured["k"][:, 4:7], joint_key)
    assert not captured["k"][:, 7:].any()


@pytest.mark.parametrize("backend", ["SAGE_ATTN", "SAGE_ATTN_3"])
def test_ring_sage_xpu_rejects_causal_without_falling_back(monkeypatch, xpu_ring, backend):
    forward_calls = []

    def fake_forward(**kwargs):
        forward_calls.append(kwargs)
        return kwargs["q"]

    _install_fake_deepsymm(monkeypatch, fake_forward)
    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", lambda *a, **k: pytest.fail("unexpected SDPA"))
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="non-causal"):
        strategy.run_attention(query, query, query, None, causal=True)
    assert not forward_calls


@pytest.mark.parametrize("backend", ["SAGE_ATTN", "SAGE_ATTN_3"])
def test_ring_sage_xpu_rejects_causal_with_valid_kv_length(monkeypatch, xpu_ring, backend):
    _install_fake_deepsymm(monkeypatch, lambda **kwargs: pytest.fail("unexpected DeepSymm call"))
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    metadata = AttentionMetadata(extra={"valid_kv_length": 12})

    with pytest.raises(ValueError, match="non-causal"):
        strategy.run_attention(query, query, query, metadata, causal=True)


@pytest.mark.parametrize(
    ("backend", "backend_kwargs"),
    [
        ("SAGE_ATTN", None),
        ("SAGE_ATTN_3", None),
        ("SAGE_ATTN_3", {"sage_variant": "pure"}),
        ("SAGE_ATTN_3", {"sage_variant": "pure", "sage_hmt": True}),
        ("SAGE_ATTN_3", {"sage_variant": "phhybrid"}),
        ("SAGE_ATTN_3", {"sage_variant": "phhybrid", "sage_hmt": True, "sage_fallback_backend": "mxfp8"}),
    ],
)
def test_ring_sage_xpu_missing_deepsymm_raises_import_error(monkeypatch, xpu_ring, backend, backend_kwargs):
    monkeypatch.setitem(sys.modules, "deep_symm", None)
    monkeypatch.delitem(sys.modules, "deep_symm.ring_attn", raising=False)
    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", lambda *a, **k: pytest.fail("unexpected SDPA"))
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=True,
        backend_kwargs=backend_kwargs,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ImportError, match="deep_symm"):
        strategy.run_attention(query, query, query, None)


@pytest.mark.parametrize("backend", ["SAGE_ATTN", "SAGE_ATTN_3"])
def test_ring_sage_xpu_missing_ring_symbol_raises_import_error(monkeypatch, xpu_ring, backend):
    ring_module = types.ModuleType("deep_symm.ring_attn")
    parent = types.ModuleType("deep_symm")
    setattr(parent, "ring_attn", ring_module)
    monkeypatch.setitem(sys.modules, "deep_symm", parent)
    monkeypatch.setitem(sys.modules, "deep_symm.ring_attn", ring_module)
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ImportError, match="ring_attn_ipc_forward"):
        strategy.run_attention(query, query, query, None)


@pytest.mark.parametrize("backend", ["SAGE_ATTN", "SAGE_ATTN_3"])
def test_ring_sage_xpu_missing_native_ring_symbols_raises_import_error(monkeypatch, xpu_ring, backend):
    native_module = types.ModuleType("deep_symm._C")
    ring_module = types.ModuleType("deep_symm.ring_attn")
    setattr(ring_module, "ring_attn_ipc_forward", lambda **kwargs: kwargs["q"])
    parent = types.ModuleType("deep_symm")
    setattr(parent, "ring_attn", ring_module)
    setattr(parent, "_C", native_module)
    monkeypatch.setitem(sys.modules, "deep_symm", parent)
    monkeypatch.setitem(sys.modules, "deep_symm.ring_attn", ring_module)
    monkeypatch.setitem(sys.modules, "deep_symm._C", native_module)
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ImportError, match="DEEPSYMM_ENABLE_RING_ATTN"):
        strategy.run_attention(query, query, query, None)


@pytest.mark.parametrize("backend", ["SAGE_ATTN", "SAGE_ATTN_3"])
def test_ring_xpu_requires_xe3p_for_deepsymm(monkeypatch, xpu_ring, backend):
    monkeypatch.setattr(xpu_ring_attn, "is_xe3p_xpu_ring", lambda: False)
    monkeypatch.setattr(
        xpu_ring_attn,
        "probe_deepsymm_ring_api",
        lambda: pytest.fail("non-Xe3P event must not probe DeepSymm"),
    )
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires an Xe3P device"):
        strategy.run_attention(query, query, query, None)


@pytest.mark.parametrize("variant", ["hybrid", "pure", "phhybrid"])
@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("batch", "batch size 1"),
        ("gqa", "requires MHA"),
        ("head_dim", "head_dim=128"),
        ("q_len", "local Q and K/V lengths to match"),
        ("mask", "attention masks are not supported"),
        ("softmax_scale", "default softmax scale"),
    ],
)
def test_ring_sage_attn3_xpu_rejects_unsupported_inputs_without_falling_back(
    monkeypatch, xpu_ring, variant, case, match
):
    _install_fake_deepsymm(monkeypatch, lambda **kwargs: pytest.fail("unexpected DeepSymm call"))
    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", lambda *a, **k: pytest.fail("unexpected SDPA"))
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=True,
        backend_kwargs={"sage_variant": variant},
    )
    batch = 2 if case == "batch" else 1
    q_heads = 4 if case == "gqa" else 2
    head_dim = 64 if case == "head_dim" else 128
    q_len = 7 if case == "q_len" else 8
    query = torch.randn(batch, q_len, q_heads, head_dim, dtype=torch.bfloat16)
    key = torch.randn(batch, 8, 2, head_dim, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    metadata = AttentionMetadata(attn_mask=torch.zeros(1, 1, 8, 8)) if case == "mask" else None
    softmax_scale = 0.5 if case == "softmax_scale" else None

    with pytest.raises(ValueError, match=match):
        strategy.run_attention(query, key, value, metadata, softmax_scale=softmax_scale)


@pytest.mark.parametrize(
    ("backend_kwargs", "match"),
    [
        ({"sage_variant": "phhybrid", "sage_outlier_mode": "q"}, "sage_outlier_mode must be 'k'"),
        ({"sage_variant": "phhybrid", "sage_outlier_mode": "q+k"}, "sage_outlier_mode must be 'k'"),
        (
            {"sage_variant": "phhybrid", "sage_outlier_heads": 2},
            r"outlier_heads in \[0, num_heads\)",
        ),
        ({"sage_variant": "phhybrid", "sage_main_head_method": "fp16"}, "sage_main_head_method"),
        ({"sage_variant": "phhybrid", "sage_fallback_backend": "fp8"}, "sage_fallback_backend"),
    ],
)
def test_ring_sage_attn3_phhybrid_rejects_invalid_config_without_falling_back(
    monkeypatch, xpu_ring, backend_kwargs, match
):
    _install_fake_deepsymm(monkeypatch, lambda **kwargs: pytest.fail("unexpected DeepSymm call"))
    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", lambda *a, **k: pytest.fail("unexpected SDPA"))
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=True,
        backend_kwargs=backend_kwargs,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=match):
        strategy.run_attention(query, query, query, None)


@pytest.mark.parametrize(
    ("variant", "hmt"),
    [
        ("hybrid", False),
        ("hybrid", True),
        ("pure", False),
        ("pure", True),
        ("phhybrid", False),
        ("phhybrid", True),
    ],
)
def test_ring_auto_sage_attn3_xpu_falls_back_to_sdpa_when_deepsymm_missing(monkeypatch, xpu_ring, variant, hmt):
    monkeypatch.setitem(sys.modules, "deep_symm", None)
    monkeypatch.delitem(sys.modules, "deep_symm.ring_attn", raising=False)
    sdpa_calls: list[torch.Tensor] = []

    def fake_sdpa(query, *args, **kwargs):
        sdpa_calls.append(query)
        return torch.full_like(query, 6.0)

    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", fake_sdpa)
    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant=variant, hmt=hmt),
    )
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=False,
        backend_kwargs=spec.backend_kwargs(),
        attn_spec=spec,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    output = strategy.run_attention(query, query, query, None)

    torch.testing.assert_close(output, torch.full_like(query, 6.0))
    assert len(sdpa_calls) == 1


@pytest.mark.parametrize("variant", ["hybrid", "pure", "phhybrid"])
def test_ring_auto_sage_attn3_xpu_falls_back_for_unsupported_inputs(monkeypatch, xpu_ring, variant):
    _install_fake_deepsymm(monkeypatch, lambda **kwargs: pytest.fail("unexpected DeepSymm call"))
    sdpa_calls: list[torch.Tensor] = []

    def fake_sdpa(query, *args, **kwargs):
        sdpa_calls.append(query)
        return torch.full_like(query, 6.0)

    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", fake_sdpa)
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref="SAGE_ATTN_3",
        attn_backend_explicit=False,
        backend_kwargs={"sage_variant": variant},
    )
    query = torch.randn(2, 8, 2, 128, dtype=torch.bfloat16)

    output = strategy.run_attention(query, query, query, None)

    torch.testing.assert_close(output, torch.full_like(query, 6.0))
    assert len(sdpa_calls) == 1


def test_ring_dense_xpu_uses_bf16_deepsymm(monkeypatch, xpu_ring):
    captured: dict[str, Any] = {}

    def fake_forward(**kwargs):
        captured.update(kwargs)
        return torch.full_like(kwargs["q"], 2.0)

    _install_fake_deepsymm(monkeypatch, fake_forward)
    sp_group = _sp_group(world=2, rank=1)
    strategy = RingParallelAttention(
        sp_group,
        attn_backend_pref="FLASH_ATTN",
        attn_backend_explicit=False,
    )
    query = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    key = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16)
    value = torch.randn_like(key)

    output = strategy.run_attention(query, key, value, None)

    torch.testing.assert_close(output, torch.full_like(query, 2.0))
    assert captured["precision"] == "bf16"
    assert "smooth_v" not in captured
    assert "qk_rotation" not in captured
    assert captured["valid_kv_lens"] is None
    assert captured["process_group"] is sp_group.ring_group


@pytest.mark.parametrize(
    "unsupported_case",
    ["missing_deepsymm", "float16", "causal", "head_dim_32"],
)
def test_ring_dense_xpu_preserves_sdpa_fallback(monkeypatch, xpu_ring, unsupported_case):
    sdpa_calls: list[dict[str, Any]] = []

    def fake_sdpa(query, key, value, **kwargs):
        sdpa_calls.append(kwargs)
        return torch.full_like(query, 5.0)

    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", fake_sdpa)
    if unsupported_case == "missing_deepsymm":
        monkeypatch.setitem(sys.modules, "deep_symm", None)
        monkeypatch.delitem(sys.modules, "deep_symm.ring_attn", raising=False)
    else:
        _install_fake_deepsymm(monkeypatch, lambda **kwargs: pytest.fail("unexpected DeepSymm call"))

    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref="FLASH_ATTN",
        attn_backend_explicit=False,
    )
    dtype = torch.float16 if unsupported_case == "float16" else torch.bfloat16
    head_dim = 32 if unsupported_case == "head_dim_32" else 64
    query = torch.randn(1, 8, 2, head_dim, dtype=dtype)
    causal = unsupported_case == "causal"

    output = strategy.run_attention(query, query, query, None, causal=causal)

    torch.testing.assert_close(output, torch.full_like(query, 5.0))
    assert len(sdpa_calls) == 1
    assert sdpa_calls[0]["causal"] is causal


def test_ring_non_xpu_paths_do_not_probe_deepsymm(monkeypatch):
    monkeypatch.setattr(
        xpu_ring_attn,
        "probe_deepsymm_ring_api",
        lambda: pytest.fail("non-XPU ring must not probe DeepSymm"),
    )
    monkeypatch.setattr(
        ring_pytorch_attn,
        "ring_pytorch_attn_func",
        lambda query, *args, **kwargs: torch.full_like(query, 9.0),
    )
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref="sdpa",
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16)

    output = strategy.run_attention(query, query, query, AttentionMetadata(extra={"valid_kv_length": 12}))

    torch.testing.assert_close(output, torch.full_like(query, 9.0))


@pytest.mark.parametrize("backend", ["SAGE_ATTN", "SAGE_ATTN_3"])
def test_ring_explicit_sage_on_non_xpu_keeps_existing_rejection(monkeypatch, backend):
    monkeypatch.setattr(
        xpu_ring_attn,
        "probe_deepsymm_ring_api",
        lambda: pytest.fail("non-XPU ring must not probe DeepSymm"),
    )
    monkeypatch.setattr(ring_pytorch_attn, "ring_pytorch_attn_func", lambda *a, **k: pytest.fail("unexpected SDPA"))
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=True,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="ring sequence parallelism has no implementation"):
        strategy.run_attention(query, query, query, None)


@pytest.mark.parametrize("backend", ["SAGE_ATTN", "SAGE_ATTN_3"])
def test_ring_auto_sage_on_non_xpu_falls_back_to_sdpa(monkeypatch, backend):
    monkeypatch.setattr(
        xpu_ring_attn,
        "probe_deepsymm_ring_api",
        lambda: pytest.fail("non-XPU ring must not probe DeepSymm"),
    )
    monkeypatch.setattr(
        ring_pytorch_attn,
        "ring_pytorch_attn_func",
        lambda query, *args, **kwargs: torch.full_like(query, 8.0),
    )
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=False,
    )
    query = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)

    output = strategy.run_attention(query, query, query, None)

    torch.testing.assert_close(output, torch.full_like(query, 8.0))


@pytest.mark.parametrize(
    ("backend", "variant", "hmt"),
    [
        ("FLASH_ATTN", None, False),
        ("SAGE_ATTN", None, False),
        ("SAGE_ATTN_3", "hybrid", False),
        ("SAGE_ATTN_3", "hybrid", True),
        ("SAGE_ATTN_3", "pure", False),
        ("SAGE_ATTN_3", "pure", True),
        ("SAGE_ATTN_3", "phhybrid", False),
        ("SAGE_ATTN_3", "phhybrid", True),
    ],
)
def test_ring_xpu_deepsymm_preserves_fullgraph_compile(monkeypatch, xpu_ring, backend, variant, hmt):
    def fake_forward(**kwargs):
        return kwargs["q"] + 1.0

    _install_fake_deepsymm(monkeypatch, fake_forward)
    spec: AttentionSpec | None = None
    if backend == "SAGE_ATTN":
        spec = AttentionSpec(
            backend="SAGE_ATTN",
            sage=SageAttnSpec(qk_rotation="none", smooth_v=False, rotation_seed=7),
        )
    elif backend == "SAGE_ATTN_3":
        sage_kwargs: dict[str, Any] = {"variant": variant, "hmt": hmt}
        if variant == "phhybrid":
            sage_kwargs.update(
                outlier_heads=1,
                main_head_method="v3_hybrid",
                outlier_mode="k",
                fallback_backend="mxfp8",
                qk_rotation="none",
                smooth_v=False,
                rotation_seed=17,
            )
        spec = AttentionSpec(
            backend="SAGE_ATTN_3",
            sage=SageAttnSpec(**sage_kwargs),
        )
    strategy = RingParallelAttention(
        _sp_group(),
        attn_backend_pref=backend,
        attn_backend_explicit=backend != "FLASH_ATTN",
        backend_kwargs=spec.backend_kwargs() if spec is not None else None,
        attn_spec=spec,
    )
    head_dim = 64 if backend == "FLASH_ATTN" else 128
    query = torch.randn(1, 8, 2, head_dim, dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    eager = strategy.run_attention(query, key, value, None)
    compiled = torch.compile(lambda q, k, v: strategy.run_attention(q, k, v, None), fullgraph=True)
    actual = compiled(query, key, value)

    torch.testing.assert_close(actual, eager)
    torch.compiler.reset()


def test_clear_deepsymm_ring_cache_only_when_imported(monkeypatch):
    monkeypatch.delitem(sys.modules, "deep_symm", raising=False)
    monkeypatch.delitem(sys.modules, "deep_symm.ring_attn", raising=False)
    assert xpu_ring_attn.clear_deepsymm_ring_cache_if_imported() is False
    assert "deep_symm.ring_attn" not in sys.modules

    calls: list[str] = []
    ring_module = types.ModuleType("deep_symm.ring_attn")
    setattr(ring_module, "ring_attn_ipc_clear_cache", lambda: calls.append("cleared"))
    parent = types.ModuleType("deep_symm")
    setattr(parent, "ring_attn", ring_module)
    monkeypatch.setitem(sys.modules, "deep_symm", parent)
    monkeypatch.setitem(sys.modules, "deep_symm.ring_attn", ring_module)

    assert xpu_ring_attn.clear_deepsymm_ring_cache_if_imported() is True
    assert calls == ["cleared"]
