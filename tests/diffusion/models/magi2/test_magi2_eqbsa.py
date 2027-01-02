# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-device RainFusion integration for MAGI-2. No checkpoint required."""

import inspect
import math
import os
from dataclasses import replace
from functools import wraps

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("mindiesd")

import mindiesd

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionConfig
from vllm_omni.diffusion.data import AttentionSpec
from vllm_omni.diffusion.models.magi2 import modeling as model
from vllm_omni.diffusion.models.magi2.attention_parallel import BaseParallel
from vllm_omni.diffusion.models.magi2.layers.npu.attention_ops import check_rainfusion_runtime, rainfusion_with_lse
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.platforms.npu import is_a5

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A2"}),
    *hardware_marks(res={"npu": "A3"}),
    *hardware_marks(res={"npu": "A5"}),
]


@pytest.fixture
def rf(monkeypatch):
    if not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    torch.manual_seed(42)
    spec = AttentionSpec(
        backend="RAINFUSION_ATTN", block_sparse={"precision": "mix" if is_a5() else "bf16", "sparsity": 0.0}
    )
    return RainFusionConfig.from_gqa_spec(spec)


@pytest.fixture
def rf_api():
    required = {"num_key_value_heads", "return_lse"}
    if not required.issubset(inspect.signature(mindiesd.sparse_attention).parameters):
        if os.getenv("MAGI2_TEST_EQBSA_EXTENDED") == "1":
            pytest.fail("Explicit RainFusion operator tests require the MindIE-SD GQA/LSE API")
        pytest.skip("Install MindIE-SD with RainFusion GQA/LSE to exercise the optional operator")


@pytest.mark.parametrize("rows", [128, 257, 513])
@pytest.mark.usefixtures("rf_api")
@torch.inference_mode()
def test_rf_lse_counts_valid_tokens(rf, rows):
    q = torch.zeros(rows, 8, 128, dtype=torch.bfloat16, device="npu")
    k = torch.zeros(rows, 1, 128, dtype=q.dtype, device=q.device)
    from unittest.mock import patch

    from vllm_omni.diffusion.attention.backends import rainfusion_attn

    with patch.object(rainfusion_attn, "rainfusion_attention", wraps=rainfusion_attn.rainfusion_attention) as dispatch:
        out, lse = rainfusion_with_lse(q, k, torch.ones_like(k), config=rf, grid=None)
        dispatch.assert_called_once()
        assert dispatch.call_args.kwargs["return_lse"]
        assert dispatch.call_args.kwargs["plan"].video_spans is None
    assert lse.shape == (8, rows) and lse.dtype == torch.float32
    torch.testing.assert_close(lse.cpu(), torch.full((8, rows), math.log(rows)), atol=0.001, rtol=0)
    torch.testing.assert_close(
        out.float().cpu(), torch.ones_like(q, dtype=torch.float32, device="cpu"), atol=0.01, rtol=0
    )


@pytest.mark.parametrize("sparsity", [0.0, 0.8])
@pytest.mark.usefixtures("rf_api")
@torch.inference_mode()
def test_rf_gqa_sink_and_padding(rf, sparsity, monkeypatch):
    config = replace(rf, sparsity=sparsity)
    check_rainfusion_runtime(config)
    valid, total = 653, 656
    q = torch.randn(total, 8, 128).bfloat16().npu()
    k, v = torch.randn(2, total, 1, 128).bfloat16().npu()
    sinks = torch.linspace(-4, 10, 8).npu()
    k[valid:] = 100
    v[valid:] = 100
    grid = (5, 8, 16)
    out, lse = mindiesd.sparse_attention(
        q[None, :valid],
        k[None, :valid],
        v[None, :valid],
        input_layout="BSND",
        head_num=8,
        num_key_value_heads=1,
        sparse_type=config.sparse_type,
        precision=config.precision,
        inner_precise=config.inner_precise,
        video_spans=[{"start": 0, "latent_shape": grid}] if sparsity else None,
        sparsity=sparsity,
        return_lse=True,
    )
    logits = torch.stack([lse[0].T, sinks.expand(valid, -1)], dim=-1)
    expected = out[0].float() * logits.softmax(-1)[..., :1]
    monkeypatch.setattr(model, "_attention_block", lambda *args: pytest.fail("unexpected attention fallback"))
    group = Magi2ParallelGroup(None, 1, 0)
    kernel = model.Magi2AttentionKernel(BaseParallel(group, group))
    kernel.rainfusion_config = config
    meta = AttentionMetadata(
        extra={
            "magi2_sinks": sinks,
            "magi2_valid": valid,
            "magi2_video_grid": grid,
            "magi2_video_rows": math.prod(grid),
        }
    )
    actual = kernel(q, k, v, meta)
    assert actual.dtype == q.dtype and actual.shape == q.shape
    assert not actual[valid:].count_nonzero()
    torch.testing.assert_close(actual[:valid].float(), expected, rtol=0.01, atol=1e-5)


@pytest.mark.usefixtures("rf_api")
@torch.inference_mode()
def test_rf_selected_steps_equal_full_blocks(rf, monkeypatch):
    group = Magi2ParallelGroup(None, 1, 0)
    kernel = model.Magi2AttentionKernel(BaseParallel(group, group))
    q = torch.randn(656, 8, 128).bfloat16().npu()
    k, v = torch.randn(2, 656, 1, 128).bfloat16().npu()
    meta = AttentionMetadata(
        extra={
            "magi2_sinks": torch.linspace(-4, 10, 8).npu(),
            "magi2_valid": 653,
            "magi2_video_grid": (5, 8, 16),
            "magi2_video_rows": 640,
        }
    )
    monkeypatch.setattr(model, "_attention_block", lambda *args: pytest.fail("unexpected attention fallback"))
    kernel.rainfusion_config = rf
    dense = kernel(q, k, v, meta)
    policy = replace(rf, sparsity=0.8, start_step=2, end_step=2)
    kernel.rainfusion_config = policy
    calls = []
    original = mindiesd.sparse_attention

    @wraps(original)
    def record(*args, **kwargs):
        assert "bsa_backend" not in kwargs
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(mindiesd, "sparse_attention", record)
    for index in range(16):
        meta.extra["magi2_dense_step"] = index in policy.dense_indices(16)
        actual = kernel(q, k, v, meta)
        if index in (0, 1, 14, 15):
            torch.testing.assert_close(actual, dense, rtol=0, atol=0)
    assert len(calls) == 16
    for index, call in enumerate(calls):
        full = index in (0, 1, 14, 15)
        assert call["inner_precise"] == rf.inner_precise
        assert call["sparsity"] == (0.0 if full else 0.8)
        assert (call["video_spans"] is None) == full


@pytest.mark.parametrize("route", ["rf_v2", "rf_v3"])
@pytest.mark.usefixtures("rf_api")
@torch.inference_mode()
def test_rainfusion_reference_layout_and_real_kv_heads(rf, route, monkeypatch):
    if route == "rf_v2" and is_a5():
        pytest.skip("RF-v2 CANN BSA requires A2/A3")
    group = Magi2ParallelGroup(None, 1, 0)
    kernel = model.Magi2AttentionKernel(BaseParallel(group, group))
    kernel.rainfusion_config = replace(rf, sparse_type=route, sparsity=0.8)
    q = torch.randn(1936, 16, 128).bfloat16().npu()
    k, v = torch.randn(2, 1936, 2, 128).bfloat16().npu()
    target = {"start": 0, "latent_shape": (5, 8, 16)}
    images = [{"start": 653, "latent_shape": (16, 32)}]
    videos = [{"start": 1165, "latent_shape": (6, 8, 16)}]
    meta = AttentionMetadata(
        extra={
            "magi2_sinks": torch.linspace(-3, 9, 16).npu(),
            "magi2_valid": 1933,
            "magi2_video_grid": target["latent_shape"],
            "magi2_video_rows": 640,
            "magi2_ref_video_spans": videos,
            "magi2_image_spans": images,
        }
    )
    original = mindiesd.sparse_attention
    calls = []

    @wraps(original)
    def record(query, key, value, **kwargs):
        assert query.shape == (1, 1933, 16, 128)
        assert key.shape == value.shape == (1, 1933, 2, 128)
        assert kwargs["num_key_value_heads"] == 2 and kwargs["sparse_type"] == route
        assert "bsa_backend" not in kwargs
        calls.append(kwargs)
        return original(query, key, value, **kwargs)

    monkeypatch.setattr(mindiesd, "sparse_attention", record)
    monkeypatch.setattr(model, "_attention_block", lambda *args: pytest.fail("unexpected attention fallback"))
    kernel(q, k, v, meta)
    assert calls[-1]["video_spans"] == [target] and "image_spans" not in calls[-1]
    kernel.rainfusion_config = replace(kernel.rainfusion_config, image_sparsity=0.5)
    out = kernel(q, k, v, meta)
    assert calls[-1]["video_spans"] == [target, *videos]
    assert calls[-1]["image_spans"] == images and calls[-1]["image_sparsity"] == 0.5
    assert out.shape == q.shape and torch.isfinite(out).all() and not out[1933:].count_nonzero()
    meta.extra["magi2_dense_step"] = True
    kernel(q, k, v, meta)
    assert calls[-1]["sparsity"] == 0 and calls[-1].get("video_spans") is None
    assert "image_spans" not in calls[-1] and "image_sparsity" not in calls[-1]


def test_rf_probe_rejects_old_and_invalid_lse(rf, monkeypatch):
    def old(q, k, v, **kwargs):
        pytest.fail("old **kwargs signature must be rejected before dispatch")

    monkeypatch.setattr(mindiesd, "sparse_attention", old)
    with pytest.raises(RuntimeError, match="return_lse"):
        check_rainfusion_runtime(rf)

    def invalid(
        q,
        k,
        v,
        *,
        num_key_value_heads,
        return_lse,
        precision,
        inner_precise,
        sparse_type,
        video_spans,
        bsa_backend=None,
        **kwargs,
    ):
        assert precision == rf.precision and inner_precise == rf.inner_precise and return_lse
        return q, torch.zeros((1, 8, 128), device=q.device, dtype=torch.float32)

    monkeypatch.setattr(mindiesd, "sparse_attention", invalid)
    with pytest.raises(RuntimeError, match="LSE probe failed"):
        check_rainfusion_runtime(rf)
