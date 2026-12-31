# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 opt-in attention, including GQA, padding and learned sinks."""

import math
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
import torch
from vllm.platforms.interface import DeviceCapability

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.data import build_attention_config
from vllm_omni.diffusion.models.magi2.attention_parallel import _SINGLE, BaseParallel
from vllm_omni.diffusion.models.magi2.layers.cuda import approx_attention
from vllm_omni.diffusion.models.magi2.modeling import Magi2AttentionKernel, attention_with_sinks
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


def resolve(config, deterministic=False, window=0):
    return approx_attention.resolve_attention(
        build_attention_config(config), deterministic=deterministic, window=window
    )


def test_default_and_cross_attention_do_not_load_providers(monkeypatch):
    monkeypatch.setitem(sys.modules, "sol_attn", None)
    monkeypatch.setitem(sys.modules, "sol_attn2", None)
    monkeypatch.setitem(sys.modules, "sageattention", None)
    assert resolve({}) is None
    assert resolve({"per_role": {"cross": "SAGE_ATTN"}}) is None
    assert resolve({"per_role": {"cross": "SOL_ATTN2"}}) is None
    assert resolve({"default": "SOL_ATTN", "per_role": {"self": "FLASH_ATTN"}}) is None


@pytest.mark.parametrize(
    "name,provider", [("SOL_ATTN", "sol_attn"), ("SOL_ATTN2", "sol_attn2"), ("SAGE_ATTN", "sageattention")]
)
def test_incompatible_modes_and_missing_provider(monkeypatch, name, provider):
    config = {"per_role": {"self": {"backend": name}}}
    with pytest.raises(ValueError, match="deterministic"):
        resolve(config, deterministic=True)
    with pytest.raises(ValueError, match="windowed"):
        resolve(config, window=4096)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        resolve(config)
    fake_gpu(monkeypatch, 10, 3)
    monkeypatch.setitem(sys.modules, provider, None)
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


def fake_gpu(monkeypatch, major, minor=0):
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_omni_platform, "get_device_capability", lambda: DeviceCapability(major, minor))


def test_sol2_checks_hardware_and_provider(monkeypatch):
    config = {"per_role": {"self": "SOL_ATTN2"}}
    monkeypatch.setitem(sys.modules, "sol_attn2", Mock(attention=lambda q, k, v, beta: None))
    fake_gpu(monkeypatch, 10)
    with pytest.raises(ValueError, match="SM103a"):
        resolve(config)
    fake_gpu(monkeypatch, 10, 3)
    with pytest.raises(ImportError, match="sol_attn2.attention"):
        resolve(config)


@pytest.mark.parametrize("beta", [True, float("nan"), float("inf"), 1e11])
def test_sol2_rejects_invalid_beta(beta):
    with pytest.raises(ValueError, match="sol_attn2_beta"):
        resolve({"per_role": {"self": {"backend": "SOL_ATTN2", "sol_attn2_beta": beta}}})


def test_sol2_beta_belongs_to_selected_backend():
    with pytest.raises(ValueError, match="requires the SOL_ATTN2"):
        resolve({"default": {"backend": "FLASH_ATTN", "sol_attn2_beta": 1.35}})
    assert resolve({"default": "SOL_ATTN2", "per_role": {"self": "FLASH_ATTN"}}) is None


@pytest.mark.parametrize("video_rows,beta_arg", [(0, None), (7, 0.0), (129, 1.2), (135, None)])
def test_sol2_packs_nonvideo_prefix_and_restores_output_and_lse_before_sink(monkeypatch, video_rows, beta_arg):
    fake_gpu(monkeypatch, 10, 3)
    valid, heads = 135, 16
    generator = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn(valid + 1, h, 128, dtype=torch.bfloat16, generator=generator) for h in (heads, 2, 2)]
    for tensor in (q, k, v):
        tensor[valid:] = float("nan")
    order = torch.cat((torch.arange(video_rows, valid), torch.arange(video_rows)))
    output = torch.randn(valid, heads, 128, dtype=torch.bfloat16, generator=generator)
    basis = torch.randn(heads, valid, generator=generator)
    denominator = torch.rand(heads, valid, generator=generator) + 0.5

    def attention(query, key, value, *, beta, prefix, return_state):
        assert return_state and prefix == valid - video_rows and beta == (0.85 if beta_arg is None else beta_arg)
        for actual, original in zip((query, key, value), (q, k, v)):
            assert actual.is_contiguous()
            packed = original[order].repeat_interleave(heads // original.shape[1], dim=1)
            assert torch.equal(actual, packed[None])
        return output[order][None], Mock(basis=basis[:, order], denominator=denominator[:, order])

    op = create_autospec(attention, side_effect=attention)
    provider = Mock(attention=op)
    monkeypatch.setitem(sys.modules, "sol_attn2", provider)
    layer = Magi2AttentionKernel(BaseParallel(_SINGLE, _SINGLE))
    layer.approximate = resolve({"per_role": {"self": {"backend": "SOL_ATTN2", "sol_attn2_beta": beta_arg}}})
    assert layer.approximate.__name__ == "sol_attention2"
    provider.load.assert_called_once_with(training=True)
    sinks = torch.linspace(-2, 2, heads)
    metadata = AttentionMetadata(extra={"magi2_valid": valid, "magi2_video_rows": video_rows, "magi2_sinks": sinks})
    dense = attention_with_sinks(q, k, v, sinks, valid)
    metadata.extra["magi2_dense_attention"] = True
    torch.testing.assert_close(layer(q, k, v, metadata), dense)
    op.assert_not_called()
    metadata.extra["magi2_dense_attention"] = False
    result = layer(q, k, v, metadata)
    assert op.call_count == int(video_rows > 0)
    if video_rows:
        lse = denominator.log() + math.log(2) * basis
        expected = (output.float() * torch.sigmoid(lse.T - sinks)[..., None]).bfloat16()
        torch.testing.assert_close(result[:valid], expected)
    else:
        torch.testing.assert_close(result, dense)
    assert not result[valid:].count_nonzero()
    metadata.extra["magi2_dense_attention"] = True
    torch.testing.assert_close(layer(q, k, v, metadata), dense)
    metadata.extra["magi2_dense_attention"] = False
    metadata.extra["magi2_valid"] = 0
    assert not layer(q, k, v, metadata).count_nonzero()
    assert op.call_count == int(video_rows > 0)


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
