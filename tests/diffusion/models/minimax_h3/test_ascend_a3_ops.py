# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and hardware verification tests for MiniMax-H3 Ascend A3 pure C/CCE operators."""

from __future__ import annotations

import ctypes
import hashlib
import math
import multiprocessing as mp
import os
import types
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.models.minimax_h3.ops.ascend_a3 import (
    ALL_LIBS,
    LIB_ATTN,
    LIB_FC1,
    LIB_MC2,
    LIB_VAE,
    MODE_LAYERNORM_ADALN,
    MODE_PURE_AR_RES,
    MODE_RMSNORM_ADALN,
    AscendA3ViTVAEDecoder,
    SioIpcContext,
    build_vae_rope_cos_sin,
    build_vae_stitch_tables,
    fc1_swiglu_a3,
    fc1_swiglu_a3_supported,
    fc1_swiglu_reference,
    fc2_mc2_tp2,
    flash_attn_bf16_all,
    flash_attn_bf16_qk_fp16_pv,
    flash_attn_forward,
    flash_attn_nz_to_bsnd,
    flash_attn_reference,
    flash_attn_supported,
    get_fc1_workspace,
    is_ascend_a3_device,
    is_ascend_a3_supported,
    mc2_a3_supported,
    mc2_epilogue_reference,
    outproj_mc2_tp2,
    p2p_reduce_add_rms_tp2,
    pack_bias_fc1_paired,
    pack_bnsd_to_hnd_nz,
    pack_mc2_weight_nz,
    pack_vae_weight_dual128,
    pack_weight_fc1_paired,
    split_vae_tiles,
    vit_vae_a3_supported,
)
from vllm_omni.diffusion.models.minimax_h3.ops.ascend_a3 import fc1_swiglu as fc1_mod
from vllm_omni.diffusion.models.minimax_h3.ops.ascend_a3 import flash_attn as attn_mod

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_PKG_DIR = (
    Path(__file__).resolve().parents[4] / "vllm_omni" / "diffusion" / "models" / "minimax_h3" / "ops" / "ascend_a3"
)


def _rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.float()
    r = ref.float()
    denom = float(torch.linalg.vector_norm(r).item())
    if denom == 0.0:
        return float(torch.linalg.vector_norm(a - r).item())
    return float(torch.linalg.vector_norm(a - r).item()) / denom


def _cos_sim(actual: torch.Tensor, ref: torch.Tensor) -> float:
    return float(F.cosine_similarity(actual.float().reshape(-1), ref.float().reshape(-1), dim=0).item())


def test_ascend_a3_package_contains_pure_sources_and_zero_binaries() -> None:
    assert (_PKG_DIR / "build.sh").is_file()
    assert (_PKG_DIR / "csrc" / "include" / "l1_l0_pipeline.h").is_file()
    assert (_PKG_DIR / "csrc" / "attn" / "flash_attn_kernel.cce").is_file()
    assert (_PKG_DIR / "csrc" / "fc1" / "fc1_swiglu_kernel.cce").is_file()
    assert (_PKG_DIR / "csrc" / "mc2" / "mc2_gemm_kernel.cce").is_file()
    assert (_PKG_DIR / "csrc" / "mc2" / "fc2_kernel.cce").is_file()
    assert (_PKG_DIR / "csrc" / "vae" / "vae_kernels.cpp").is_file()
    binaries = list(_PKG_DIR.rglob("*.so")) + list(_PKG_DIR.rglob("*.o"))
    assert binaries == [], f"Precompiled binaries must not live in source tree: {binaries}"


def test_capability_gate_rejects_cpu_cuda_a2_a5_and_unbuilt_a3(monkeypatch, tmp_path) -> None:
    assert not is_ascend_a3_device(torch.device("cpu"))
    assert not is_ascend_a3_supported(torch.device("cpu"))

    def _make_stub(dev_name: str):
        return types.SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            get_device_name=lambda _idx=0: dev_name,
        )

    monkeypatch.setenv("VLLM_OMNI_MINIMAX_H3_A3_LIB_DIR", str(tmp_path))

    for unsupported_name in ("Ascend910B4", "Ascend950DT_950x", "NVIDIA H100"):
        monkeypatch.setattr(torch, "npu", _make_stub(unsupported_name), raising=False)
        assert not is_ascend_a3_device(torch.device("npu", 0))
        assert not is_ascend_a3_supported(torch.device("npu", 0))

    monkeypatch.setattr(torch, "npu", _make_stub("Ascend910_9392"), raising=False)
    assert is_ascend_a3_device(torch.device("npu", 0))
    assert not is_ascend_a3_supported(torch.device("npu", 0))
    assert not mc2_a3_supported(torch.device("npu", 0))
    assert not vit_vae_a3_supported(torch.device("npu", 0))

    (tmp_path / LIB_ATTN).write_bytes(b"")
    assert is_ascend_a3_supported(torch.device("npu", 0), lib_name=LIB_ATTN)
    assert not is_ascend_a3_supported(torch.device("npu", 0), lib_name=LIB_FC1)
    for lib_name in ALL_LIBS:
        (tmp_path / lib_name).write_bytes(b"")
    assert is_ascend_a3_supported(torch.device("npu", 0))


def test_flash_attn_cpu_fallback_and_strict_gate() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 2, 160, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 160, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 160, 128, dtype=torch.float16)

    assert not flash_attn_supported(q, k, v)
    out = flash_attn_bf16_qk_fp16_pv(q, k, v, used_seqlen=140, out_bsnd=True)
    ref = flash_attn_reference(q, k, v, used_seqlen=140, out_bsnd=True)
    assert out.shape == (1, 160, 2, 128)
    assert out.dtype == torch.float16
    assert torch.equal(out, ref)
    assert float(out[:, 140:, :, :].abs().max().item()) == 0.0

    with pytest.raises(RuntimeError):
        flash_attn_forward(q, k, v, fallback=False)


def test_fc1_packers_reference_and_l49_extreme_cpu() -> None:
    torch.manual_seed(1)
    m_dim, k_dim, n_half = 32, 256, 224
    x = torch.randn(m_dim, k_dim, dtype=torch.bfloat16)
    w_gate = torch.randn(n_half, k_dim, dtype=torch.bfloat16) / math.sqrt(k_dim)
    w_up = torch.randn(n_half, k_dim, dtype=torch.bfloat16) / math.sqrt(k_dim)
    b_gate = torch.randn(n_half, dtype=torch.float32)
    b_up = torch.randn(n_half, dtype=torch.float32)

    assert not fc1_swiglu_a3_supported(x, w_gate, w_up)
    w_packed = pack_weight_fc1_paired(w_gate, w_up)
    b_packed = pack_bias_fc1_paired(b_gate, b_up)
    assert w_packed.shape == (2, k_dim // 16, 14, 16, 16)
    assert b_packed.shape == (2 * n_half,)

    x_ext = x.clone()
    x_ext[0, 0] = 14194.0
    x_ext[1, 0] = -180.0
    out_ext = fc1_swiglu_reference(x_ext, w_gate, w_up, b_gate=b_gate, b_up=b_up)
    assert not torch.isnan(out_ext).any() and not torch.isinf(out_ext).any()


def test_mc2_weight_pack_and_epilogue_reference_cpu() -> None:
    torch.manual_seed(2)
    w = torch.randn(512, 256, dtype=torch.bfloat16)
    w_nz = pack_mc2_weight_nz(w)
    assert w_nz.shape == (2, 16, 16, 16, 16)
    w_rec = w_nz.permute(0, 2, 3, 1, 4).contiguous().view(512, 256)
    assert torch.equal(w_rec, w)

    m_dim, n_dim = 48, 256
    y0 = torch.randn(m_dim, n_dim, dtype=torch.bfloat16)
    y1 = torch.randn(m_dim, n_dim, dtype=torch.bfloat16)
    res = torch.randn(m_dim, n_dim, dtype=torch.bfloat16)
    gate = torch.randn(2, n_dim, dtype=torch.bfloat16)
    gamma = torch.ones(n_dim, dtype=torch.bfloat16)
    scale = torch.randn(2, n_dim, dtype=torch.bfloat16)
    shift = torch.randn(2, n_dim, dtype=torch.bfloat16)

    for mode in (MODE_RMSNORM_ADALN, MODE_LAYERNORM_ADALN, MODE_PURE_AR_RES):
        out = mc2_epilogue_reference(
            y0, y1, residual=res, gate=gate, gamma=gamma, scale=scale, shift=shift, mode=mode, n_text=16
        )
        if mode == MODE_PURE_AR_RES:
            assert isinstance(out, torch.Tensor) and out.shape == (m_dim, n_dim)
        else:
            oh, om = out
            assert oh.shape == (m_dim, n_dim) and om.shape == (m_dim, n_dim)
            assert not torch.isnan(om).any()


def test_vae_tiling_stitch_and_weight_pack_cpu() -> None:
    y_starts, y_lens, y_ov = split_vae_tiles(4096)
    assert len(y_starts) == 21
    assert all(length == 256 for length in y_lens)
    assert all(ov >= 64 for ov in y_ov)
    y_idx, x_idx, y_map, y_w, xb_map, x_w = build_vae_stitch_tables(512, 512)
    assert len(y_idx) == 3 and len(x_idx) == 3
    assert y_map.shape == (512, 4) and y_w.shape == (512, 2)
    assert xb_map.shape == (32, 4) and x_w.shape == (2, 512)
    assert torch.allclose(y_w.sum(dim=-1), torch.ones(512))
    assert torch.allclose(x_w.sum(dim=0), torch.ones(512))

    w_packed = pack_vae_weight_dual128(torch.randn(1024, 1024))
    assert w_packed.shape == (4, 8, 2, 8, 8, 16, 16)
    assert w_packed.dtype == torch.float16

    cs = build_vae_rope_cos_sin(16, 16, rope_theta=100.0)
    assert cs.shape == (2, 261, 16) and cs.dtype == torch.float32


def test_direct_native_entrypoints_raise_when_unsupported() -> None:
    x = torch.randn(16, 256, dtype=torch.bfloat16)
    w_packed = pack_weight_fc1_paired(
        torch.randn(224, 256, dtype=torch.bfloat16),
        torch.randn(224, 256, dtype=torch.bfloat16),
    )
    with pytest.raises(RuntimeError):
        fc1_swiglu_a3(x, w_packed)

    q_nz = pack_bnsd_to_hnd_nz(torch.randn(1, 2, 128, 128, dtype=torch.bfloat16))
    k_nz = pack_bnsd_to_hnd_nz(torch.randn(1, 2, 128, 128, dtype=torch.bfloat16))
    v_nz = pack_bnsd_to_hnd_nz(torch.randn(1, 2, 128, 128, dtype=torch.float16))
    with pytest.raises(RuntimeError):
        flash_attn_nz_to_bsnd(q_nz, k_nz, v_nz, 1, 2, 128)

    with pytest.raises(RuntimeError):
        SioIpcContext(rank=0, local_device=0, peer_device=1)

    with pytest.raises(RuntimeError):
        AscendA3ViTVAEDecoder({}, latents_mean=[0.0] * 24, latents_std=[1.0] * 24, device="cpu")


def test_fc1_swiglu_concurrent_streams_isolated_workspace(monkeypatch) -> None:
    monkeypatch.setattr(fc1_mod, "_WORKSPACE_CACHE", {})
    monkeypatch.setattr(fc1_mod, "_CONFIGURED_LIBS", set())
    monkeypatch.setattr(fc1_mod, "is_ascend_a3_supported", lambda _dev, lib_name=None: True)

    stream_a = types.SimpleNamespace(npu_stream=0x1001)
    stream_b = types.SimpleNamespace(npu_stream=0x2002)
    active_stream = [stream_a]
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(current_device=lambda: 0, current_stream=lambda _dev=None: active_stream[0]),
        raising=False,
    )

    launches: list[tuple[int, int]] = []

    class _FakeFc1Lib:
        def minimax_h3_a3_fc1_swiglu_launch(
            self,
            _x,
            _w,
            _b,
            _out,
            ws_ptr,
            *_rest,
        ) -> int:
            launches.append((int(ws_ptr), int(_rest[-1])))
            return 0

    monkeypatch.setattr(fc1_mod, "_get_fc1_lib", lambda: _FakeFc1Lib())

    x1 = torch.randn(16, 256, dtype=torch.bfloat16)
    x2 = torch.randn(16, 256, dtype=torch.bfloat16)
    w_packed = torch.empty((2, 16, 14, 16, 16), dtype=torch.bfloat16)

    active_stream[0] = stream_a
    fc1_swiglu_a3(x1, w_packed)
    active_stream[0] = stream_b
    fc1_swiglu_a3(x2, w_packed)

    active_stream[0] = stream_a
    fc1_swiglu_a3(x1, w_packed)
    active_stream[0] = stream_b
    fc1_swiglu_a3(x2, w_packed)

    ws_a1, s_a1 = launches[0]
    ws_b1, s_b1 = launches[1]
    ws_a2, s_a2 = launches[2]
    ws_b2, s_b2 = launches[3]

    assert (s_a1, s_b1, s_a2, s_b2) == (0x1001, 0x2002, 0x1001, 0x2002)
    assert ws_a1 != ws_b1
    assert ws_a2 == ws_a1
    assert ws_b2 == ws_b1
    assert set(fc1_mod._WORKSPACE_CACHE.keys()) == {(0, 0x1001), (0, 0x2002)}
    assert fc1_mod._WORKSPACE_CACHE[(0, 0x1001)] is not fc1_mod._WORKSPACE_CACHE[(0, 0x2002)]

    custom_ws = torch.empty((fc1_mod._WORKSPACE_FLOATS,), dtype=torch.float32)
    active_stream[0] = stream_a
    fc1_swiglu_a3(x1, w_packed, workspace=custom_ws)
    assert launches[4] == (custom_ws.data_ptr(), 0x1001)
    assert launches[4][0] not in (ws_a1, ws_b1)


def test_flash_attn_concurrent_streams_isolated_workspace(monkeypatch) -> None:
    monkeypatch.setattr(attn_mod, "_WS_CACHE", {})
    monkeypatch.setattr(attn_mod, "_KV_NZ_CACHE", {})
    monkeypatch.setattr(attn_mod, "_CONFIGURED_LIBS", set())
    monkeypatch.setattr(attn_mod, "is_ascend_a3_supported", lambda _dev, lib_name=None: True)

    stream_a = types.SimpleNamespace(npu_stream=0x3001)
    stream_b = types.SimpleNamespace(npu_stream=0x4002)
    active_stream = [stream_a]
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(current_device=lambda: 0, current_stream=lambda _dev=None: active_stream[0]),
        raising=False,
    )

    launches: list[tuple[int, int, int]] = []
    nz_launches: list[tuple[int, int]] = []

    class _FakeAttnLib:
        def minimax_h3_a3_attn_workspace_bytes(self, _num_aics: int) -> int:
            return 4096

        def minimax_h3_a3_attn_kv_nz_bytes(self, _b: int, _h: int, _s: int) -> int:
            return 8192

        def minimax_h3_a3_flash_attn_launch(self, _q, _k, _v, _o, ws_ptr, kv_nz_ptr, *_rest) -> int:
            launches.append((int(ws_ptr), int(kv_nz_ptr), int(_rest[-1])))
            return 0

        def minimax_h3_a3_flash_attn_launch_nz(self, _q, _k, _v, _o, ws_ptr, *_rest) -> int:
            nz_launches.append((int(ws_ptr), int(_rest[-1])))
            return 0

    monkeypatch.setattr(attn_mod, "_get_attn_lib", lambda: _FakeAttnLib())

    q = torch.randn(1, 2, 128, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 128, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 128, 128, dtype=torch.float16)

    active_stream[0] = stream_a
    flash_attn_forward(q, k, v, fallback=False)
    active_stream[0] = stream_b
    flash_attn_forward(q, k, v, fallback=False)
    active_stream[0] = stream_a
    flash_attn_forward(q, k, v, fallback=False)

    assert launches[0][2] == 0x3001 and launches[1][2] == 0x4002 and launches[2][2] == 0x3001
    assert launches[0][0] != launches[1][0]
    assert launches[0][1] != launches[1][1]
    assert launches[2][0] == launches[0][0]
    assert launches[2][1] == launches[0][1]

    q_nz = pack_bnsd_to_hnd_nz(q)
    k_nz = pack_bnsd_to_hnd_nz(k)
    v_nz = pack_bnsd_to_hnd_nz(v)
    active_stream[0] = stream_a
    flash_attn_nz_to_bsnd(q_nz, k_nz, v_nz, 1, 2, 128)
    active_stream[0] = stream_b
    flash_attn_nz_to_bsnd(q_nz, k_nz, v_nz, 1, 2, 128)

    assert nz_launches[0][1] == 0x3001 and nz_launches[1][1] == 0x4002
    assert nz_launches[0][0] != nz_launches[1][0]


def test_vit_vae_decode_returns_caller_owned_result_and_supports_out(monkeypatch) -> None:
    stream = types.SimpleNamespace(npu_stream=0x5001, synchronize=lambda: None)
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(current_stream=lambda _dev=None: stream), raising=False)

    calls = [0]

    class _FakeVaeLib:
        def minimax_h3_a3_vae_decode_24layers(self, *_args) -> None:
            pass

        def minimax_h3_a3_vae_stitch4k_uint8(
            self,
            _tiles,
            _ym,
            _yw,
            _xbm,
            _xw,
            rgb_ptr,
            h_out,
            w_out,
            _nx,
            _stream,
        ) -> None:
            calls[0] += 1
            ctypes.memset(int(rgb_ptr), calls[0], int(h_out) * int(w_out) * 3)

    decoder = AscendA3ViTVAEDecoder.__new__(AscendA3ViTVAEDecoder)
    decoder.device = torch.device("cpu")
    decoder._lib = _FakeVaeLib()
    decoder.num_layers = 0
    decoder.tile_size = 256
    decoder.overlap_min = 64
    decoder.vae_ratio = 16
    decoder.max_tiles = 1
    decoder._stitch_cache = {}
    dummy = torch.empty(1, dtype=torch.float16)
    for name in (
        "w_emb_32_nz",
        "b_emb_fused",
        "reg_tokens",
        "layer0_norm1_w",
        "cos_sin",
        "w_proj_out",
        "b_proj_out",
        "x_buf",
        "x_norm_buf",
        "ws_buf",
        "_act_pool",
        "all_tiles_buf",
    ):
        setattr(decoder, name, dummy)
    decoder._layer_ptrs = None
    decoder._super_scratch_elems = 0
    decoder.z_hwc32_buf = torch.zeros((16, 16, 32), dtype=torch.float16)
    decoder.rgb_dev_buf = torch.empty((256, 256, 3), dtype=torch.uint8)

    z = torch.zeros((1, 24, 16, 16), dtype=torch.float16)
    first = decoder.decode_to_rgb_uint8(z)
    second = decoder.decode_to_rgb_uint8(z)

    assert first.data_ptr() != decoder.rgb_dev_buf.data_ptr()
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(first, torch.full((256, 256, 3), 1, dtype=torch.uint8))
    assert torch.equal(second, torch.full((256, 256, 3), 2, dtype=torch.uint8))

    out_buf = torch.empty((256, 256, 3), dtype=torch.uint8)
    returned = decoder.decode_to_rgb_uint8(z, out=out_buf)
    assert returned is out_buf
    assert torch.equal(out_buf, torch.full((256, 256, 3), 3, dtype=torch.uint8))
    assert torch.equal(first, torch.full((256, 256, 3), 1, dtype=torch.uint8))
    assert torch.equal(second, torch.full((256, 256, 3), 2, dtype=torch.uint8))

    with pytest.raises(ValueError):
        decoder.decode_to_rgb_uint8(z, out=torch.empty((128, 256, 3), dtype=torch.uint8))
    with pytest.raises(ValueError):
        decoder.decode_to_rgb_uint8(z, out=torch.empty((256, 256, 3), dtype=torch.float16))


def _skip_unless_a3_lib(lib_name: str):
    return pytest.mark.skipif(
        not is_ascend_a3_supported(lib_name=lib_name),
        reason=f"Requires Ascend A3 (dav-2201) NPU with compiled {lib_name}",
    )


@_skip_unless_a3_lib(LIB_ATTN)
@pytest.mark.parametrize(
    ("batch", "heads", "seq_len", "used", "layout", "mode", "out_bsnd"),
    [
        (1, 4, 256, 200, "BNSD", "fp16", False),
        (1, 4, 384, 300, "BNSD", "bf16_qk", False),
        (1, 4, 512, 450, "BNSD", "bf16_qk", True),
        (1, 4, 2048, 2000, "BNSD", "bf16_qk", False),
        (1, 4, 2048, 2000, "BNSD", "bf16_all", False),
        (2, 4, 512, 450, "BSND", "bf16_qk", False),
        (1, 4, 16512, 16487, "BNSD", "bf16_qk", True),
    ],
)
def test_a3_flash_attn_accuracy(
    batch: int,
    heads: int,
    seq_len: int,
    used: int,
    layout: str,
    mode: str,
    out_bsnd: bool,
) -> None:
    device = torch.device("npu:0")
    torch.manual_seed(42)
    shape = (batch, heads, seq_len, 128) if layout == "BNSD" else (batch, seq_len, heads, 128)
    qk_dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    v_dtype = torch.bfloat16 if mode == "bf16_all" else torch.float16
    q = torch.randn(shape, device=device, dtype=qk_dtype)
    k = torch.randn(shape, device=device, dtype=qk_dtype)
    v = torch.randn(shape, device=device, dtype=v_dtype)
    if used < seq_len:
        if layout == "BNSD":
            q[:, :, used:, :] = 1e4
            k[:, :, used:, :] = 1e4
            v[:, :, used:, :] = 1e4
        else:
            q[:, used:, :, :] = 1e4
            k[:, used:, :, :] = 1e4
            v[:, used:, :, :] = 1e4

    out = flash_attn_forward(q, k, v, used_seqlen=used, layout=layout, out_bsnd=out_bsnd, fallback=False)
    torch.npu.synchronize()
    ref = flash_attn_reference(q, k, v, used_seqlen=used, layout=layout, out_bsnd=out_bsnd)

    assert not torch.isnan(out).any() and not torch.isinf(out).any()
    emit_bsnd = (layout == "BSND") or out_bsnd
    out_b = out.transpose(1, 2) if emit_bsnd else out
    ref_b = ref.transpose(1, 2) if emit_bsnd else ref
    if used < seq_len:
        assert float(out_b[:, :, used:, :].abs().max().item()) == 0.0

    rel = _rel_l2(out_b[:, :, :used, :], ref_b[:, :, :used, :])
    cos = _cos_sim(out_b[:, :, :used, :], ref_b[:, :, :used, :])
    tol = 6e-3 if mode == "bf16_all" else 3e-3
    assert rel <= tol, f"rel_L2={rel:.4e} > {tol}"
    assert cos >= 0.9999, f"cos_sim={cos:.6f} < 0.9999"


@_skip_unless_a3_lib(LIB_ATTN)
def test_a3_flash_attn_l49_extreme_14194_and_nz_path() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(7)
    batch, heads, seq_len, used = 1, 4, 2048, 2000
    q = torch.randn((batch, heads, seq_len, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((batch, heads, seq_len, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn((batch, heads, seq_len, 128), device=device, dtype=torch.bfloat16)
    q[:, :, 0, 0] = 14194.0
    k[:, :, 0, 0] = 1.0
    v[:, :, 0, 0] = 14194.0

    out = flash_attn_bf16_all(q, k, v, used_seqlen=used, fallback=False)
    torch.npu.synchronize()
    assert not torch.isnan(out).any(), "NaN on L49 extreme 14194"
    assert not torch.isinf(out).any(), "Inf on L49 extreme 14194"
    ref = flash_attn_reference(q, k, v, used_seqlen=used)
    assert _cos_sim(out[:, :, :used, :], ref[:, :, :used, :]) >= 0.9999

    scale = 1.0 / math.sqrt(128.0)
    v16 = torch.randn((batch, heads, seq_len, 128), device=device, dtype=torch.float16)
    q_nz = pack_bnsd_to_hnd_nz(q, used_seqlen=used, scale=scale)
    k_nz = pack_bnsd_to_hnd_nz(k, used_seqlen=used, scale=1.0)
    v_nz = pack_bnsd_to_hnd_nz(v16, used_seqlen=used, scale=1.0)
    out_nz = flash_attn_nz_to_bsnd(q_nz, k_nz, v_nz, batch, heads, seq_len, used_seqlen=used, scale=1.0, out_bsnd=True)
    torch.npu.synchronize()
    ref_nz = flash_attn_reference(q, k, v16, used_seqlen=used, out_bsnd=True)
    assert _rel_l2(out_nz[:, :used, :, :], ref_nz[:, :used, :, :]) <= 3e-3


@_skip_unless_a3_lib(LIB_FC1)
def test_a3_fc1_swiglu_accuracy_and_l49_extreme() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(123)
    k_dim, n_half = 5376, 7168
    wg = (torch.randn((n_half, k_dim), dtype=torch.bfloat16, device=device) / math.sqrt(k_dim)).contiguous()
    wu = (torch.randn((n_half, k_dim), dtype=torch.bfloat16, device=device) / math.sqrt(k_dim)).contiguous()
    wp = pack_weight_fc1_paired(wg, wu)
    bg = (torch.randn((n_half,), dtype=torch.float32, device=device) * 0.25).contiguous()
    bu = (torch.randn((n_half,), dtype=torch.float32, device=device) * 0.25).contiguous()
    bp = pack_bias_fc1_paired(bg, bu)

    for m_dim in (135, 544, 4103):
        x = (torch.randn((m_dim, k_dim), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        out = fc1_swiglu_a3(x, wp, bias_paired=bp)
        torch.npu.synchronize()
        ref = fc1_swiglu_reference(x, wg, wu, b_gate=bg, b_up=bu)
        assert not torch.isnan(out).any() and not torch.isinf(out).any()
        assert _rel_l2(out, ref) <= 2e-4
        assert _cos_sim(out, ref) >= 0.99999

    x_ext = (torch.randn((288, k_dim), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    x_ext[0, :] = 0.0
    x_ext[0, 0] = 180.0
    x_ext[1, :] = 0.0
    x_ext[1, 0] = -180.0
    x_ext[2, :] = 0.0
    x_ext[2, 1] = 14194.0
    wg_ext = wg.clone()
    wu_ext = wu.clone()
    wg_ext[:, 0] = 1.0
    wu_ext[:, 1] = 1.0
    wp_ext = pack_weight_fc1_paired(wg_ext, wu_ext)
    out_ext = fc1_swiglu_a3(x_ext, wp_ext)
    torch.npu.synchronize()
    ref_ext = fc1_swiglu_reference(x_ext, wg_ext, wu_ext)
    assert not torch.isnan(out_ext).any() and not torch.isinf(out_ext).any()
    assert _rel_l2(out_ext, ref_ext) <= 2e-4


@_skip_unless_a3_lib(LIB_FC1)
def test_a3_fc1_swiglu_overlapping_streams_same_device() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(321)
    k_dim, n_half = 5376, 7168
    wg = (torch.randn((n_half, k_dim), dtype=torch.bfloat16, device=device) / math.sqrt(k_dim)).contiguous()
    wu = (torch.randn((n_half, k_dim), dtype=torch.bfloat16, device=device) / math.sqrt(k_dim)).contiguous()
    wp = pack_weight_fc1_paired(wg, wu)
    x1 = (torch.randn((288, k_dim), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    x2 = (torch.randn((288, k_dim), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
    torch.npu.synchronize()

    s1 = torch.npu.Stream(device=device)
    s2 = torch.npu.Stream(device=device)
    with torch.npu.stream(s1):
        ws1 = get_fc1_workspace(device)
        out1 = fc1_swiglu_a3(x1, wp)
    with torch.npu.stream(s2):
        ws2 = get_fc1_workspace(device)
        out2 = fc1_swiglu_a3(x2, wp)
    s1.synchronize()
    s2.synchronize()

    assert ws1.data_ptr() != ws2.data_ptr()
    assert _rel_l2(out1, fc1_swiglu_reference(x1, wg, wu)) <= 2e-4
    assert _rel_l2(out2, fc1_swiglu_reference(x2, wg, wu)) <= 2e-4


def _ref_vit_vae_decode_f32(
    state_dict: dict[str, torch.Tensor],
    latents_mean: list[float],
    latents_std: list[float],
    z: torch.Tensor,
    *,
    num_layers: int = 24,
    rope_theta: float = 100.0,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference for MiniMax-H3-Image 24-layer ViT-VAE decoder."""
    dev = z.device
    z_f = z.float()
    _, _, h_lat, w_lat = z_f.shape
    h_out, w_out = h_lat * 16, w_lat * 16
    y_idx, x_idx, y_map, y_w, xb_map, x_w = build_vae_stitch_tables(h_out, w_out, device=dev)
    l_mean = torch.tensor(latents_mean, dtype=torch.float32, device=dev).view(1, 24, 1, 1)
    l_std = torch.tensor(latents_std, dtype=torch.float32, device=dev).view(1, 24, 1, 1)
    z_denorm = z_f * l_std + l_mean
    w_pq = state_dict["post_quant_conv.weight"].float().to(dev)
    b_pq = state_dict["post_quant_conv.bias"].float().to(dev)
    z_pq = F.conv2d(z_denorm, w_pq, b_pq)[0]

    tiles = []
    for yi in y_idx:
        for xi in x_idx:
            y0, x0 = yi // 16, xi // 16
            tiles.append(z_pq[:, y0 : y0 + 16, x0 : x0 + 16].permute(1, 2, 0).reshape(256, 24))
    z_tiles = torch.stack(tiles, dim=0)
    b_tiles = z_tiles.shape[0]

    x = F.linear(
        z_tiles,
        state_dict["decoder.x_embedder.weight"].float().to(dev),
        state_dict["decoder.x_embedder.bias"].float().to(dev),
    )
    reg = state_dict["decoder.register_tokens"].float().to(dev).view(1, 4, 1024).expand(b_tiles, -1, -1)
    zero_tok = torch.zeros((b_tiles, 1, 1024), dtype=torch.float32, device=dev)
    x = torch.cat([x, reg, zero_tok], dim=1)

    cs = build_vae_rope_cos_sin(16, 16, rope_theta=rope_theta, device=dev)
    cos_t = cs[0].view(1, 1, 261, 16)
    sin_t = cs[1].view(1, 1, 261, 16)

    def _rms(t: torch.Tensor, w: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
        out = t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps)
        return out * w if w is not None else out

    def _rope(t: torch.Tensor) -> torch.Tensor:
        x0, x1, x_pass = t[..., :16], t[..., 16:32], t[..., 32:]
        return torch.cat([x0 * cos_t - x1 * sin_t, x1 * cos_t + x0 * sin_t, x_pass], dim=-1)

    for i in range(num_layers):
        p = f"decoder.transformer_blocks.{i}."
        h = _rms(x, state_dict[p + "norm1.weight"].float().to(dev))
        qkv = F.linear(
            h, state_dict[p + "attn.to_qkv.weight"].float().to(dev), state_dict[p + "attn.to_qkv.bias"].float().to(dev)
        )
        qkv = qkv.view(b_tiles, 261, 16, 3, 64).permute(3, 0, 2, 1, 4)
        q, k, v = _rope(_rms(qkv[0])), _rope(_rms(qkv[1])), qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.permute(0, 2, 1, 3).reshape(b_tiles, 261, 1024)
        attn_out = F.linear(
            attn,
            state_dict[p + "attn.to_out.weight"].float().to(dev),
            state_dict[p + "attn.to_out.bias"].float().to(dev),
        )
        x = x + attn_out * state_dict[p + "scale1"].float().to(dev)

        h2 = _rms(x, state_dict[p + "norm2.weight"].float().to(dev))
        fc1 = F.linear(h2, state_dict[p + "ff.w1.weight"].float().to(dev), state_dict[p + "ff.w1.bias"].float().to(dev))
        gate, up = fc1.chunk(2, dim=-1)
        ff = F.linear(
            F.silu(gate) * up,
            state_dict[p + "ff.w2.weight"].float().to(dev),
            state_dict[p + "ff.w2.bias"].float().to(dev),
        )
        x = x + ff * state_dict[p + "scale2"].float().to(dev)

    h_final = F.layer_norm(
        x[:, :256, :],
        (1024,),
        state_dict["decoder.norm_out.weight"].float().to(dev),
        state_dict["decoder.norm_out.bias"].float().to(dev),
        eps=1e-6,
    )
    patches = F.linear(
        h_final,
        state_dict["decoder.proj_out.weight"].float().to(dev),
        state_dict["decoder.proj_out.bias"].float().to(dev),
    )
    tiles_img = patches.view(b_tiles, 16, 16, 3, 16, 16).permute(0, 1, 4, 2, 5, 3).reshape(b_tiles, 256, 256, 3)

    ny, nx = len(y_idx), len(x_idx)
    tiles_grid = tiles_img.view(ny, nx, 256, 256, 3)
    y_map_c = y_map.cpu().numpy()
    y_w_c = y_w.cpu().numpy()
    xb_map_c = xb_map.cpu().numpy()
    x_w_c = x_w.cpu().numpy()
    tiles_np = tiles_grid.cpu().numpy()
    out_img = np.zeros((h_out, w_out, 3), dtype=np.float32)
    for y in range(h_out):
        ty0, ly0, ty1, ly1 = y_map_c[y]
        wy0, wy1 = y_w_c[y]
        for xb in range(w_out // 16):
            tx0, lx0, tx1, lx1 = xb_map_c[xb]
            xs = slice(xb * 16, (xb + 1) * 16)
            wx0 = x_w_c[0, xs][:, None]
            wx1 = x_w_c[1, xs][:, None]
            p00 = tiles_np[ty0, tx0, ly0, lx0 * 16 : (lx0 + 1) * 16]
            row0 = p00 if tx1 < 0 else (p00 * wx0 + tiles_np[ty0, tx1, ly0, lx1 * 16 : (lx1 + 1) * 16] * wx1)
            if ty1 < 0:
                val = row0
            else:
                p10 = tiles_np[ty1, tx0, ly1, lx0 * 16 : (lx0 + 1) * 16]
                row1 = p10 if tx1 < 0 else (p10 * wx0 + tiles_np[ty1, tx1, ly1, lx1 * 16 : (lx1 + 1) * 16] * wx1)
                val = row0 * wy0 + row1 * wy1
            out_img[y, xs] = val
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = np.clip((out_img * std + mean) * 255.0, 0.0, 255.0)
    return torch.from_numpy(np.rint(rgb).astype(np.uint8))


@_skip_unless_a3_lib(LIB_VAE)
def test_a3_vit_vae_24layers_psnr() -> None:
    device = torch.device("npu:0")
    torch.manual_seed(99)
    num_layers = 24
    sd: dict[str, torch.Tensor] = {
        "post_quant_conv.weight": torch.randn(24, 24, 1, 1) * 0.1,
        "post_quant_conv.bias": torch.randn(24) * 0.05,
        "decoder.x_embedder.weight": torch.randn(1024, 24) * 0.1,
        "decoder.x_embedder.bias": torch.randn(1024) * 0.02,
        "decoder.register_tokens": torch.randn(1, 4, 1024) * 0.1,
        "decoder.norm_out.weight": torch.ones(1024) + torch.randn(1024) * 0.05,
        "decoder.norm_out.bias": torch.randn(1024) * 0.02,
        "decoder.proj_out.weight": torch.randn(768, 1024) * 0.03,
        "decoder.proj_out.bias": torch.randn(768) * 0.05,
    }
    for i in range(num_layers):
        p = f"decoder.transformer_blocks.{i}."
        sd[p + "norm1.weight"] = torch.ones(1024) + torch.randn(1024) * 0.05
        sd[p + "norm2.weight"] = torch.ones(1024) + torch.randn(1024) * 0.05
        sd[p + "attn.to_qkv.weight"] = torch.randn(3072, 1024) * 0.02
        sd[p + "attn.to_qkv.bias"] = torch.randn(3072) * 0.01
        sd[p + "attn.to_out.weight"] = torch.randn(1024, 1024) * 0.02
        sd[p + "attn.to_out.bias"] = torch.randn(1024) * 0.01
        sd[p + "scale1"] = torch.full((1024,), 0.1)
        sd[p + "ff.w1.weight"] = torch.randn(8192, 1024) * 0.02
        sd[p + "ff.w1.bias"] = torch.randn(8192) * 0.01
        sd[p + "ff.w2.weight"] = torch.randn(1024, 4096) * 0.02
        sd[p + "ff.w2.bias"] = torch.randn(1024) * 0.01
        sd[p + "scale2"] = torch.full((1024,), 0.1)

    l_mean = [0.0] * 24
    l_std = [1.0] * 24
    decoder = AscendA3ViTVAEDecoder(
        sd,
        latents_mean=l_mean,
        latents_std=l_std,
        device=device,
        num_layers=num_layers,
        max_tiles=9,
        max_out_h=512,
        max_out_w=512,
    )
    z = torch.randn((1, 24, 32, 32), dtype=torch.float16, device=device)
    rgb_cce = decoder.decode_to_rgb_uint8(z)
    torch.npu.synchronize()
    rgb_ref = _ref_vit_vae_decode_f32(sd, l_mean, l_std, z, num_layers=num_layers)

    diff = rgb_cce.cpu().float() - rgb_ref.float()
    mse = float(diff.pow(2).mean().item())
    psnr = 100.0 if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)
    assert psnr > 56.0, f"ViT-VAE PSNR={psnr:.2f} dB <= 56.0 dB"


def _mc2_worker(rank: int, dev_id: int, peer_id: int, session_id: str, lib_dir: str, q_out, q_in) -> None:
    if lib_dir:
        os.environ["VLLM_OMNI_MINIMAX_H3_A3_LIB_DIR"] = lib_dir
    import torch_npu  # noqa: F401

    torch.npu.set_device(dev_id)
    dev = f"npu:{dev_id}"

    def _make(seed: int, shape: tuple[int, ...], scale: float = 0.03) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16).to(dev)

    def _sha(t: torch.Tensor) -> str:
        return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    with SioIpcContext(rank=rank, world_size=2, local_device=dev_id, peer_device=peer_id, session_id=session_id) as ctx:
        assert ctx.is_sio, "Expected same-card dual-die SIO topology"
        for kind, m_dim, k_dim, n_dim in (
            ("outproj", 544, 3584, 5376),
            ("fc2", 544, 7168, 5376),
        ):
            x0 = _make(10 + k_dim, (m_dim, k_dim))
            x1 = _make(20 + k_dim, (m_dim, k_dim))
            w0 = _make(30 + k_dim, (n_dim, k_dim))
            w1 = _make(40 + k_dim, (n_dim, k_dim))
            res = _make(50, (m_dim, n_dim), 0.5)
            gate = _make(60, (2, n_dim), 0.8)
            gamma = _make(70, (n_dim,), 1.0)
            scale = _make(80, (2, n_dim), 0.2)
            shift = _make(90, (2, n_dim), 0.1)

            x_loc = x0 if rank == 0 else x1
            w_loc = pack_mc2_weight_nz(w0 if rank == 0 else w1)
            fn = outproj_mc2_tp2 if kind == "outproj" else fc2_mc2_tp2
            oh, om = fn(
                ctx,
                x_loc,
                w_loc,
                residual=res,
                gate=gate,
                gamma=gamma,
                scale=scale,
                shift=shift,
                mode=MODE_RMSNORM_ADALN,
                w_is_nz=True,
                n_text=32,
            )
            torch.npu.synchronize()
            y0 = (x0.float() @ w0.float().t()).to(torch.bfloat16)
            y1 = (x1.float() @ w1.float().t()).to(torch.bfloat16)
            ref_h, ref_m = mc2_epilogue_reference(
                y0,
                y1,
                residual=res,
                gate=gate,
                gamma=gamma,
                scale=scale,
                shift=shift,
                mode=MODE_RMSNORM_ADALN,
                n_text=32,
            )
            q_out.put((kind, rank, _rel_l2(oh, ref_h), _rel_l2(om, ref_m), _sha(oh), _sha(om)))
            assert q_in.get() == "ok"

        lx0 = _make(200, (544, 5376), 0.3)
        lx1 = _make(201, (544, 5376), 0.3)
        res = _make(202, (544, 5376), 0.5)
        gamma = _make(203, (5376,), 1.0)
        oh, om = p2p_reduce_add_rms_tp2(
            ctx, lx0 if rank == 0 else lx1, residual=res, gamma=gamma, mode=MODE_RMSNORM_ADALN
        )
        torch.npu.synchronize()
        ref_h, ref_m = mc2_epilogue_reference(lx0, lx1, residual=res, gamma=gamma, mode=MODE_RMSNORM_ADALN)
        q_out.put(("p2p", rank, _rel_l2(oh, ref_h), _rel_l2(om, ref_m), _sha(oh), _sha(om)))
        assert q_in.get() == "ok"


def _find_sio_pair() -> tuple[int, int] | None:
    """Return logical (dev0, dev1) indices on the same physical dual-die A3 card, if present."""
    dev_cnt = int(torch.npu.device_count())
    if dev_cnt < 2:
        return None
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if vis:
        phys = [int(x) for x in vis.split(",") if x.strip().isdigit()]
        for i in range(min(len(phys), dev_cnt)):
            for j in range(i + 1, min(len(phys), dev_cnt)):
                if phys[i] // 2 == phys[j] // 2:
                    return i, j
        return None
    return 0, 1


@_skip_unless_a3_lib(LIB_MC2)
def test_a3_mc2_dual_die_sio_accuracy_and_bit_exactness() -> None:
    pair = _find_sio_pair()
    if pair is None:
        pytest.skip("Requires >= 2 Ascend A3 dies on a same-card SIO pair")
    dev0, dev1 = pair
    ctx_mp = mp.get_context("spawn")
    q_out = ctx_mp.Queue()
    q_in0 = ctx_mp.Queue()
    q_in1 = ctx_mp.Queue()
    sid = f"pytest_{uuid.uuid4().hex[:8]}"
    lib_dir = os.environ.get("VLLM_OMNI_MINIMAX_H3_A3_LIB_DIR", "")
    p0 = ctx_mp.Process(target=_mc2_worker, args=(0, dev0, dev1, sid, lib_dir, q_out, q_in0))
    p1 = ctx_mp.Process(target=_mc2_worker, args=(1, dev1, dev0, sid, lib_dir, q_out, q_in1))
    p0.start()
    p1.start()
    try:
        for _ in range(3):
            r_a = q_out.get(timeout=120)
            r_b = q_out.get(timeout=120)
            q_in0.put("ok")
            q_in1.put("ok")
            assert r_a[0] == r_b[0]
            for r in (r_a, r_b):
                assert r[2] <= 2e-3, f"{r[0]} rank{r[1]} hidden rel_L2={r[2]}"
                assert r[3] <= 2e-3, f"{r[0]} rank{r[1]} mod rel_L2={r[3]}"
            assert r_a[4] == r_b[4] and r_a[5] == r_b[5], f"{r_a[0]} rank0!=rank1 bit-exact mismatch"
        p0.join(timeout=60)
        p1.join(timeout=60)
        assert p0.exitcode == 0 and p1.exitcode == 0
    finally:
        for p in (p0, p1):
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
