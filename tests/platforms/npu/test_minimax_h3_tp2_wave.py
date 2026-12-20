# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and Gloo parity tests for opt-in NPU MiniMax-H3 TP2 Wave + Pitched LaserFA."""

from __future__ import annotations

import inspect
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.platforms.npu.models import minimax_h3_tp2_wave as wave

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _pipeline():
    model = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(model)
    model.transformer = torch.nn.Module()
    return model


def _cfg(**additional):
    return OmniDiffusionConfig(additional_config=additional)


def test_default_off_leaves_transformer_untouched():
    model = _pipeline()
    wave.apply_minimax_h3_tp2_wave(model, _cfg())
    assert not hasattr(model.transformer, "_npu_tp2_wave_runner")


@pytest.mark.parametrize(
    "additional,match",
    [
        ({"npu_tp2_wave_mode": "invalid"}, "npu_tp2_wave_mode"),
        ({"npu_tp2_wave_strict": "true"}, "npu_tp2_wave_strict must be a bool"),
        ({"npu_tp2_wave_p2p": 1}, "npu_tp2_wave_p2p must be a bool"),
    ],
)
def test_invalid_wave_config_rejected(additional, match):
    model = _pipeline()
    with pytest.raises(ValueError, match=match):
        wave.apply_minimax_h3_tp2_wave(model, _cfg(**additional))
    assert not hasattr(model.transformer, "_npu_tp2_wave_runner")


def test_explicit_wave_mode_installs_runner():
    model = _pipeline()
    wave.apply_minimax_h3_tp2_wave(model, _cfg(npu_tp2_wave_mode="joint", npu_tp2_wave_strict=False))
    assert callable(getattr(model.transformer, "_npu_tp2_wave_runner", None))


def test_validate_single_request_lengths_and_pitch_bounds():
    cu = torch.tensor([0, 16504, 16528], dtype=torch.int32)
    assert (
        wave.validate_single_request_lengths(
            packed_total=16528, max_seqlen=16504, cu_seqlens=cu, total=16528, num_requests=1, check_cu=True
        )
        == 16504
    )
    for bad in [
        dict(max_seqlen=0),
        dict(max_seqlen=16529),
        dict(packed_total=16527),
        dict(num_requests=2),
        dict(cu_seqlens=torch.tensor([0, 16505, 16528], dtype=torch.int32)),
    ]:
        kw = dict(packed_total=16528, max_seqlen=16504, cu_seqlens=cu, total=16528, num_requests=1, check_cu=True)
        kw.update(bad)
        with pytest.raises(ValueError):
            wave.validate_single_request_lengths(**kw)

    assert wave.align_laser_pitch(16512) == 16640
    assert wave.compute_laser_pre_tokens(16512) == 128
    assert wave.compute_laser_pre_tokens(16640) == wave.MAX_PRE_TOKENS
    assert wave.can_use_pitched_laser(16528, 16504)
    assert not wave.can_use_pitched_laser(16641, 16639)


def test_abi_sha256_mismatch_refuses_direct_laser():
    wave.verify_laser_wrapper_backend.cache_clear()
    with tempfile.TemporaryDirectory() as tmp:
        fake_path = Path(tmp) / "ascend_laser_attention.py"
        fake_path.write_text("# modified wrapper\n", encoding="utf-8")
        fake_mod = ModuleType("mindiesd.layers.flash_attn.ascend_laser_attention")
        fake_mod.AscendLaserAttention = type("FakeLaser", (), {})
        fake_mod.ops = SimpleNamespace()
        with (
            patch.dict(
                sys.modules,
                {
                    "mindiesd": ModuleType("mindiesd"),
                    "mindiesd.layers": ModuleType("mindiesd.layers"),
                    "mindiesd.layers.flash_attn": ModuleType("mindiesd.layers.flash_attn"),
                    "mindiesd.layers.flash_attn.ascend_laser_attention": fake_mod,
                },
            ),
            patch.object(inspect, "getfile", return_value=str(fake_path)),
        ):
            with pytest.raises(RuntimeError, match="SHA256 mismatch"):
                wave.verify_laser_wrapper_backend()
    wave.verify_laser_wrapper_backend.cache_clear()


def test_checked_pitched_dense_bitwise_verify_and_fallback():
    t, valid = 16512, 16487
    ref = torch.randn(t, 28 * 128, dtype=torch.bfloat16)
    bad = ref.clone()
    bad[0, 0] += 1.0
    calls = []

    def base_dense(attn, qkv, rope, v_len):
        calls.append((len(qkv), v_len))
        return ref

    attn = SimpleNamespace(
        head_dim=128,
        num_heads=28,
        q_norm=SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16), variance_epsilon=1e-5),
        k_norm=SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16), variance_epsilon=1e-5),
    )
    qkv = torch.empty((t, 1), dtype=torch.bfloat16)
    rope = torch.empty((t, 96), dtype=torch.float32)
    backend = (
        SimpleNamespace(la_postprocess_output=lambda y, dt, seq, hd: y),
        SimpleNamespace(laser_attention=lambda *args: (None, torch.empty(1))),
    )

    dense_ok = wave.make_checked_pitched_dense(base_dense, 256.0, enabled=True, strict=True)
    with (
        patch.object(wave, "prepare_pitched_qkv", return_value=(qkv, qkv, qkv)),
        patch.object(wave, "verify_laser_wrapper_backend", return_value=backend),
        patch.object(wave, "finish_pitched_output", return_value=ref.clone()),
    ):
        assert torch.equal(dense_ok(attn, qkv, rope, valid), ref)
        assert torch.equal(dense_ok(attn, qkv, rope, valid), ref)
    assert len(calls) == 1

    calls.clear()
    dense_safe = wave.make_checked_pitched_dense(base_dense, 256.0, enabled=True, strict=False)
    with (
        patch.object(wave, "prepare_pitched_qkv", return_value=(qkv, qkv, qkv)),
        patch.object(wave, "verify_laser_wrapper_backend", return_value=backend),
        patch.object(wave, "finish_pitched_output", return_value=bad) as mock_finish,
    ):
        assert torch.equal(dense_safe(attn, qkv, rope, valid), ref)
        assert torch.equal(dense_safe(attn, qkv, rope, valid), ref)
    assert mock_finish.call_count == 1
    assert len(calls) == 2


def test_p2p_scratch_reuse_and_exact_parity():
    torch.manual_seed(0)
    n, dim, hidden = 8, 16, 24
    x0 = torch.randn(2 * n, dim, dtype=torch.float32)
    x1 = torch.randn(2 * n, dim, dtype=torch.float32)
    w0 = torch.randn(dim, dim, dtype=torch.float32)
    w1 = torch.randn(dim, dim, dtype=torch.float32)
    ref_full = torch.nn.functional.linear(x0, w0) + torch.nn.functional.linear(x1, w1)
    ref_shards = [ref_full[:n], ref_full[n:]]

    scratches = [
        (torch.empty((n, dim), dtype=torch.float32), torch.empty((n, dim), dtype=torch.float32)),
        (torch.empty((n, dim), dtype=torch.float32), torch.empty((n, dim), dtype=torch.float32)),
    ]
    seen_ptrs = []
    fake_group = object()

    peer_sends = [
        torch.mm(x0[n:], w0.t()),
        torch.mm(x1[:n], w1.t()),
    ]
    outputs = []
    for rank, (x, w, peer_send) in enumerate([(x0, w0, peer_sends[1]), (x1, w1, peer_sends[0])]):

        def _fake_single(ops, _ps=peer_send):
            for op in ops:
                seen_ptrs.append(op.tensor.data_ptr())
                if op.op is torch.distributed.irecv:
                    op.tensor.copy_(_ps)
            return [SimpleNamespace(wait=lambda: None)]

        with (
            patch.object(
                torch.distributed,
                "P2POp",
                side_effect=lambda op, tensor, peer, group=None: SimpleNamespace(
                    op=op, tensor=tensor, peer=peer, group=group
                ),
            ),
            patch.object(torch.distributed, "batch_isend_irecv", side_effect=_fake_single),
        ):
            out = wave._row_linear_p2p_reduce_scatter(x, w, group=fake_group, rank=rank, p2p_scratch=scratches[rank])
            outputs.append(out)
    assert torch.allclose(outputs[0], ref_shards[0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(outputs[1], ref_shards[1], atol=1e-5, rtol=1e-5)
    expected_ptrs = {t.data_ptr() for pair in scratches for t in pair}
    assert set(seen_ptrs) == expected_ptrs

    h0 = torch.randn(n, dim, dtype=torch.float32)
    h1 = torch.randn(n, dim, dtype=torch.float32)
    fc1_0, fc1_1 = torch.randn(hidden, dim), torch.randn(hidden, dim)
    fc2_0, fc2_1 = torch.randn(dim, hidden), torch.randn(dim, hidden)
    h_full = torch.cat([h0, h1], dim=0)
    mlp_ref = torch.nn.functional.linear(
        torch.nn.functional.silu(torch.nn.functional.linear(h_full, fc1_0)), fc2_0
    ) + torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(h_full, fc1_1)), fc2_1)
    peer_out_for_r0 = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(h0, fc1_1)), fc2_1)
    mlp0 = SimpleNamespace(
        fc1=SimpleNamespace(weight=fc1_0),
        fc2=SimpleNamespace(weight=fc2_0),
        act_fn=torch.nn.functional.silu,
    )
    stage = [0]

    def _fake_mlp_r0(ops):
        step = stage[0]
        stage[0] += 1
        for op in ops:
            assert op.tensor.data_ptr() in expected_ptrs
            if op.op is torch.distributed.irecv:
                op.tensor.copy_(h1 if step == 0 else peer_out_for_r0)
        return [SimpleNamespace(wait=lambda: None)]

    with (
        patch.object(
            torch.distributed,
            "P2POp",
            side_effect=lambda op, tensor, peer, group=None: SimpleNamespace(
                op=op, tensor=tensor, peer=peer, group=group
            ),
        ),
        patch.object(torch.distributed, "batch_isend_irecv", side_effect=_fake_mlp_r0),
    ):
        got_r0 = wave._mlp_double_overlap_p2p(h0, mlp0, group=fake_group, rank=0, p2p_scratch=scratches[0])
    assert torch.allclose(got_r0, mlp_ref[:n], atol=1e-5, rtol=1e-5)
