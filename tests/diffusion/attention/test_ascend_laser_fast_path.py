# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import types

import pytest
import torch

from vllm_omni.diffusion.attention.backends import flash_attn as fa_module
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_impl() -> FlashAttentionImpl:
    impl = FlashAttentionImpl.__new__(FlashAttentionImpl)
    impl.softmax_scale = 1.0 / (128**0.5)
    return impl


def _install_fake_mindiesd(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_a5: bool = False,
    include_laser_op: bool = True,
    output_dtype: torch.dtype | None = None,
) -> list[dict[str, object]]:
    recorded: list[dict[str, object]] = []

    mindiesd_pkg = types.ModuleType("mindiesd")
    layers_pkg = types.ModuleType("mindiesd.layers")
    custom_ops_mod = types.ModuleType("mindiesd.layers._custom_ops")
    utils_pkg = types.ModuleType("mindiesd.utils")
    platform_mod = types.ModuleType("mindiesd.utils.get_platform")

    def fake_is_a5_device() -> bool:
        return is_a5

    platform_mod.is_a5_device = fake_is_a5_device  # type: ignore[attr-defined]

    if include_laser_op:

        def fake_laser_attention(
            q_buf: torch.Tensor,
            k_buf: torch.Tensor,
            v_buf: torch.Tensor,
            atten_mask: object,
            alibi_mask: object,
            drop_mask: object,
            scale: float,
            head_num: int,
            layout: str,
            keep_prob: float,
            pre_tokens: int,
            next_tokens: int,
            is_high_precision: bool,
        ) -> tuple[None, torch.Tensor]:
            recorded.append(
                {
                    "q_ptr": q_buf.data_ptr(),
                    "k_ptr": k_buf.data_ptr(),
                    "v_ptr": v_buf.data_ptr(),
                    "q_shape": tuple(q_buf.shape),
                    "k_shape": tuple(k_buf.shape),
                    "v_shape": tuple(v_buf.shape),
                    "v_dtype": v_buf.dtype,
                    "q_tail_max": float(q_buf[:, :, -1, :].abs().max().item()),
                    "k_tail_max": float(k_buf[:, :, -1, :].abs().max().item()),
                    "v_tail_max": float(v_buf[:, :, -1, :].abs().max().item()),
                    "scale": scale,
                    "head_num": head_num,
                    "layout": layout,
                    "keep_prob": keep_prob,
                    "pre_tokens": pre_tokens,
                    "next_tokens": next_tokens,
                    "is_high_precision": is_high_precision,
                }
            )
            out = q_buf if output_dtype is None else q_buf.to(output_dtype)
            return None, out

        custom_ops_mod.laser_attention = fake_laser_attention  # type: ignore[attr-defined]

    layers_pkg._custom_ops = custom_ops_mod  # type: ignore[attr-defined]
    utils_pkg.get_platform = platform_mod  # type: ignore[attr-defined]
    mindiesd_pkg.layers = layers_pkg  # type: ignore[attr-defined]
    mindiesd_pkg.utils = utils_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mindiesd", mindiesd_pkg)
    monkeypatch.setitem(sys.modules, "mindiesd.layers", layers_pkg)
    monkeypatch.setitem(sys.modules, "mindiesd.layers._custom_ops", custom_ops_mod)
    monkeypatch.setitem(sys.modules, "mindiesd.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, "mindiesd.utils.get_platform", platform_mod)
    return recorded


@pytest.fixture(autouse=True)
def clear_scratch_pool():
    fa_module._ASCEND_LASER_SCRATCH_POOL.clear()
    yield
    fa_module._ASCEND_LASER_SCRATCH_POOL.clear()


def test_direct_laser_guards_and_fallbacks(monkeypatch: pytest.MonkeyPatch):
    impl = _make_impl()
    q = torch.ones((1, 4096, 2, 128), dtype=torch.bfloat16)
    k = torch.ones((1, 4096, 2, 128), dtype=torch.bfloat16)
    v = torch.ones((1, 4096, 2, 128), dtype=torch.bfloat16)

    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    assert impl._try_direct_laser_attention_npu(q, k, v, scale=0.1, input_scale=256.0) is None

    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    _install_fake_mindiesd(monkeypatch, is_a5=True)
    assert impl._try_direct_laser_attention_npu(q, k, v, scale=0.1, input_scale=256.0) is None

    _install_fake_mindiesd(monkeypatch, is_a5=False, include_laser_op=False)
    assert impl._try_direct_laser_attention_npu(q, k, v, scale=0.1, input_scale=256.0) is None

    _install_fake_mindiesd(monkeypatch, is_a5=False, include_laser_op=True)
    assert impl._try_direct_laser_attention_npu(q, k, v, scale=0.1, input_scale=1.0) is None
    assert (
        impl._try_direct_laser_attention_npu(
            q[:, :3999], k[:, :3999], v[:, :3999], scale=0.1, input_scale=256.0
        )
        is None
    )
    assert (
        impl._try_direct_laser_attention_npu(
            q, k.to(torch.float16), v.to(torch.float16), scale=0.1, input_scale=256.0
        )
        is None
    )


def test_direct_laser_shared_pool_and_tail_zeroing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    recorded = _install_fake_mindiesd(monkeypatch)

    impl_layer0 = _make_impl()
    impl_layer1 = _make_impl()

    q_long = torch.full((1, 4120, 2, 128), 4.0, dtype=torch.bfloat16)
    k_long = torch.full((1, 4120, 2, 128), 4.0, dtype=torch.bfloat16)
    v_long = torch.full((1, 4120, 2, 128), 4.0, dtype=torch.bfloat16)
    out0 = impl_layer0._try_direct_laser_attention_npu(q_long, k_long, v_long, scale=0.5, input_scale=2.0)
    assert out0 is not None
    assert out0.shape == q_long.shape
    assert out0.dtype == torch.bfloat16
    assert torch.equal(out0, q_long)

    q_short = torch.full((1, 4100, 2, 128), 6.0, dtype=torch.bfloat16)
    k_short = torch.full((1, 4100, 2, 128), 6.0, dtype=torch.bfloat16)
    v_short = torch.full((1, 4100, 2, 128), 6.0, dtype=torch.bfloat16)
    out1 = impl_layer1._try_direct_laser_attention_npu(q_short, k_short, v_short, scale=0.5, input_scale=2.0)
    assert out1 is not None
    assert out1.shape == q_short.shape
    assert len(fa_module._ASCEND_LASER_SCRATCH_POOL) == 1
    assert recorded[0]["q_ptr"] == recorded[1]["q_ptr"]
    assert recorded[0]["k_ptr"] == recorded[1]["k_ptr"]
    assert recorded[0]["v_ptr"] == recorded[1]["v_ptr"]
    assert recorded[0]["pre_tokens"] == 4352 - 4120
    assert recorded[1]["pre_tokens"] == 4352 - 4100
    assert recorded[1]["next_tokens"] == 1
    assert recorded[1]["v_dtype"] == torch.float16
    assert recorded[1]["q_tail_max"] == 0.0
    assert recorded[1]["k_tail_max"] == 0.0
    assert recorded[1]["v_tail_max"] == 0.0


def test_direct_laser_independent_q_k_padding_and_non_bf16_cast(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    recorded = _install_fake_mindiesd(monkeypatch, output_dtype=torch.float32)

    impl = _make_impl()
    q = torch.ones((1, 119056, 1, 128), dtype=torch.bfloat16)
    k = torch.ones((1, 118500, 1, 128), dtype=torch.bfloat16)
    v = torch.ones((1, 118500, 1, 128), dtype=torch.bfloat16)

    out = impl._try_direct_laser_attention_npu(q, k, v, scale=0.25, input_scale=2.0)
    assert out is not None
    assert out.shape == q.shape
    assert out.dtype == torch.bfloat16
    assert recorded[0]["q_shape"] == (1, 1, 119296, 128)
    assert recorded[0]["k_shape"] == (1, 1, 118528, 128)
    assert recorded[0]["v_shape"] == (1, 1, 118528, 128)
    assert recorded[0]["pre_tokens"] == 118528 - 118500
