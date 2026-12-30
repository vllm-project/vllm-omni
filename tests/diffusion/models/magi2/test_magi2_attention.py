# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 opt-in attention, including GQA, padding and learned sinks."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.data import build_attention_config
from vllm_omni.diffusion.models.magi2.attention_parallel import _SINGLE, BaseParallel
from vllm_omni.diffusion.models.magi2.layers.cuda import approx_attention
from vllm_omni.diffusion.models.magi2.modeling import Magi2AttentionKernel
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


def resolve(config, deterministic=False, window=0):
    return approx_attention.resolve_attention(
        build_attention_config(config), deterministic=deterministic, window=window
    )


def test_default_and_cross_attention_do_not_load_providers(monkeypatch):
    monkeypatch.setitem(sys.modules, "sol_attn", None)
    monkeypatch.setitem(sys.modules, "sageattention", None)
    assert resolve({}) is None
    assert resolve({"per_role": {"cross": "SAGE_ATTN"}}) is None
    assert resolve({"default": "SOL_ATTN", "per_role": {"self": "FLASH_ATTN"}}) is None


@pytest.mark.parametrize("name", ["SOL_ATTN", "SAGE_ATTN"])
def test_incompatible_modes_and_missing_provider(monkeypatch, name):
    config = {"per_role": {"self": {"backend": name}}}
    with pytest.raises(ValueError, match="deterministic"):
        resolve(config, deterministic=True)
    with pytest.raises(ValueError, match="windowed"):
        resolve(config, window=4096)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        resolve(config)
    fake_gpu(monkeypatch, 9)
    monkeypatch.setitem(sys.modules, "sol_attn" if name == "SOL_ATTN" else "sageattention", None)
    with pytest.raises(ImportError):
        resolve(config)


def test_unrelated_block_selection_has_no_provider():
    config = SimpleNamespace(
        strategy=None, resolve_with_source=lambda role: (SimpleNamespace(name="block_sparse"), role)
    )
    assert approx_attention.resolve_attention(config, deterministic=False, window=0) is None


def test_incompatible_sol_interface_fails_at_selection(monkeypatch):
    fake_gpu(monkeypatch, 10)
    monkeypatch.setitem(sys.modules, "sol_attn", SimpleNamespace(interface=SimpleNamespace(_to_cute_tensors=Mock())))
    with pytest.raises(ImportError, match="0.5.0"):
        resolve({"per_role": {"self": "SOL_ATTN"}})


def test_sol_dense_steps_require_sol_and_a_nonnegative_integer():
    from vllm_omni.diffusion.models.magi2.pipeline import _sol_dense_steps

    config = SimpleNamespace(custom_pipeline_args={}, additional_config={})
    assert _sol_dense_steps(config, None) == 0
    for invalid in (-1, True, 1.5, "3"):
        config.custom_pipeline_args["magi2_sol_dense_steps"] = invalid
        with pytest.raises(ValueError, match="non-negative integer"):
            _sol_dense_steps(config, approx_attention.sol_attention)
    config.custom_pipeline_args["magi2_sol_dense_steps"] = 3
    with pytest.raises(ValueError, match="SOL_ATTN"):
        _sol_dense_steps(config, None)
    assert _sol_dense_steps(config, approx_attention.sol_attention) == 3


def test_sol_dense_prefix_restarts_at_step_zero():
    layer = Magi2AttentionKernel(BaseParallel(_SINGLE, _SINGLE))
    layer.sol_dense_steps = 3
    q = torch.zeros(3, 2, 8)
    k = q[:, :1]
    v = torch.ones_like(k)
    layer.approximate = Mock(__name__="sol_attention", return_value=(torch.zeros_like(q[:2]), torch.zeros(2, 2)))
    metadata = AttentionMetadata(extra={"magi2_valid": 2, "magi2_video_rows": 1, "magi2_sinks": torch.zeros(2)})
    for step in (0, 1, 2, 3, 5, 0):
        metadata.extra["magi2_step_index"] = step
        result = layer(q, k, v, metadata)
        torch.testing.assert_close(result[:2], torch.full_like(q[:2], 2 / 3 if step < 3 else 0))
        assert not result[2:].count_nonzero()
    assert layer.approximate.call_count == 2


def test_musa_fused_ulysses_respects_video_kv_capture_and_replay(monkeypatch):
    from vllm_omni.diffusion.models.magi2 import modeling
    from vllm_omni.diffusion.models.magi2.layers.musa import sage_attention_ops, sage_ulysses_ops

    group = replace(_SINGLE, world_size=2)
    layer = Magi2AttentionKernel(BaseParallel(group, group), sage_attention=True)
    q = torch.zeros(2, 2, 8)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    fused = Mock(return_value=q)
    monkeypatch.setattr(current_omni_platform, "is_musa", lambda: True)
    monkeypatch.setattr(sage_attention_ops, "is_musa_sage_attention_enabled", lambda query: False)
    monkeypatch.setattr(sage_ulysses_ops, "is_musa_sage_ulysses_enabled", lambda query: True)
    monkeypatch.setattr(sage_ulysses_ops, "ulysses_fp8_sage_attention_with_sink", fused)

    def local(q, k, v, sinks, valid, layout, attend, block, **kwargs):
        return attend(q, k, v, sinks, valid)

    monkeypatch.setattr(modeling, "distributed_attention", local)
    metadata = AttentionMetadata(extra={"magi2_valid": 2, "magi2_sinks": torch.zeros(2)})
    layer(q, k, v, metadata)
    fused.assert_called_once()
    cache = Mock()
    metadata.extra["magi2_capture_kv"] = (cache, 3)
    layer(q, k, v, metadata)
    cache.capture.assert_called_once_with(3, k, v)
    del metadata.extra["magi2_capture_kv"]
    metadata.extra["magi2_replay_kv"] = (k[:1], v[:1])
    torch.testing.assert_close(layer(q, k, v, metadata), torch.full_like(q, 0.75))
    fused.assert_called_once()


def fake_gpu(monkeypatch, major):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_omni_platform, "get_device_capability", lambda: SimpleNamespace(major=major, minor=0))


@pytest.mark.parametrize("major,heads", [(9, 8), (10, 4), (12, 16)])
def test_sage_corrects_natural_lse_once_and_never_reads_padding(monkeypatch, major, heads):
    fake_gpu(monkeypatch, major)
    n = 13
    q = torch.ones(16, heads, 128, dtype=torch.bfloat16)
    k = q[:, : max(1, heads // 8)]
    q[n:] = float("nan")
    logits = torch.randn(heads, n, dtype=torch.float32)
    sinks = torch.linspace(-2, 2, heads)
    output = torch.randn_like(q[:n])
    op = Mock(return_value=(output[None], logits[None]))
    pkg = SimpleNamespace(
        core=SimpleNamespace(SM90_ENABLED=major == 9, SM89_ENABLED=major != 9),
        sageattn_qk_int8_pv_fp8_cuda_sm90=op if major == 9 else None,
        sageattn_qk_int8_pv_fp8_cuda=op if major != 9 else None,
    )
    monkeypatch.setitem(sys.modules, "sageattention", pkg)
    with monkeypatch.context() as patch:
        patch.setattr(pkg, "core", SimpleNamespace(SM90_ENABLED=False, SM89_ENABLED=False))
        with pytest.raises(ImportError, match="CUDA extension"):
            resolve({"per_role": {"self": "SAGE_ATTN"}})
    layout = BaseParallel(_SINGLE, _SINGLE)
    layer = Magi2AttentionKernel(layout)
    layer.approximate = resolve({"per_role": {"self": "SAGE_ATTN"}})
    metadata = AttentionMetadata(extra={"magi2_valid": n, "magi2_video_rows": 9, "magi2_sinks": sinks})
    result = layer(q, k, k, metadata)
    op.assert_called_once()
    assert op.call_args.kwargs["return_lse"]
    assert op.call_args.kwargs["tensor_layout"] == "NHD"
    assert all(x.shape[1] == n and torch.isfinite(x).all() for x in op.call_args.args)
    expected = (output.float() * torch.sigmoid(logits.T - sinks)[..., None]).bfloat16()
    assert torch.equal(result[:n], expected)
    assert not result[n:].count_nonzero()
    metadata.extra["magi2_valid"] = 0
    assert not layer(q, k, k, metadata).count_nonzero()
    op.assert_called_once()
    layer.layout = replace(layout, outer=SimpleNamespace(world_size=2))
    with pytest.raises(ValueError, match="pure Ulysses"):
        layer(q, k, k, metadata)


@pytest.mark.parametrize(
    "rows,video_rows,expected",
    [
        (319, 128, [False, False, True, True, True]),
        (319, 129, [False, False, True, True, True]),
        (319, 0, [True] * 5),
        (319, 319, None),
    ],
)
def test_sol_exact_blocks_cover_every_non_video_position(rows, video_rows, expected):
    mask = approx_attention._exact_blocks(rows, video_rows, 64, torch.device("cpu"))
    assert (mask.tolist() if mask is not None else None) == expected
