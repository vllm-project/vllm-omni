# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for MiniMax-H3 TP2 Wave and Pitched LaserFA."""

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

    def _packed_swiglu(x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    h0 = torch.randn(n, dim, dtype=torch.float32)
    h1 = torch.randn(n, dim, dtype=torch.float32)
    # Mirror MiniMaxH3MLP packed [gate, up] projection (2 * hidden -> hidden).
    fc1_0, fc1_1 = torch.randn(2 * hidden, dim), torch.randn(2 * hidden, dim)
    fc2_0, fc2_1 = torch.randn(dim, hidden), torch.randn(dim, hidden)
    h_full = torch.cat([h0, h1], dim=0)
    mlp_ref = torch.nn.functional.linear(
        _packed_swiglu(torch.nn.functional.linear(h_full, fc1_0)), fc2_0
    ) + torch.nn.functional.linear(_packed_swiglu(torch.nn.functional.linear(h_full, fc1_1)), fc2_1)
    peer_out_for_r0 = torch.nn.functional.linear(_packed_swiglu(torch.nn.functional.linear(h0, fc1_1)), fc2_1)
    mlp0 = SimpleNamespace(
        fc1=SimpleNamespace(weight=fc1_0),
        fc2=SimpleNamespace(weight=fc2_0),
        act_fn=_packed_swiglu,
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
    assert got_r0.shape == (n, dim)
    assert torch.allclose(got_r0, mlp_ref[:n], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("p2p", [False, True])
def test_run_tp2_wave_stack_two_layers_executes_cleanly(p2p):
    torch.manual_seed(3)
    total, dim, hidden = 16, 16, 24
    half = total // 2

    def _packed_swiglu(x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    def _make_block(layer_index: int):
        w_qkv = torch.randn(3 * dim, dim)
        w_out = torch.randn(dim, dim)
        w_fc1 = torch.randn(2 * hidden, dim)
        w_fc2 = torch.randn(dim, hidden)
        adaln = tuple(torch.zeros(1, dim) for _ in range(6))
        return SimpleNamespace(
            layer_index=layer_index,
            adaln_proj=lambda t_emb, _a=adaln: _a,
            norm1=SimpleNamespace(weight=torch.ones(dim), variance_epsilon=1e-5),
            norm2=SimpleNamespace(weight=torch.ones(dim), variance_epsilon=1e-5),
            attn=SimpleNamespace(
                qkv_proj=SimpleNamespace(weight=w_qkv),
                out_proj=SimpleNamespace(weight=w_out),
            ),
            mlp=SimpleNamespace(
                fc1=type(
                    "_FakeFc1",
                    (),
                    {"weight": w_fc1, "__call__": lambda self, z: (torch.nn.functional.linear(z, self.weight), None)},
                )(),
                fc2=SimpleNamespace(weight=w_fc2),
                act_fn=_packed_swiglu,
            ),
        )

    blocks = [_make_block(0), _make_block(1)]
    x = torch.randn(total, dim)
    idx = torch.zeros(total, dtype=torch.long)
    rope = torch.zeros(total, 96)
    cu = torch.tensor([0, total, total], dtype=torch.int32)
    fake_group = object()

    fake_op = SimpleNamespace(
        rms_norm_indexed_scale_shift=lambda r, w, s, c, i, eps: r,
        indexed_gate_rms_norm_scale_shift=lambda r, g, b, w, s, c, i, eps: (r + b, r + b),
        indexed_gate=lambda r, g, b, i: r + b,
    )

    def _fake_dense(attn, qkv, r_tbl, valid):
        return qkv[:, :dim]

    def _fake_all_gather(out, inp, group=None, async_op=False):
        out[:half].copy_(inp)
        out[half:].copy_(inp)
        return SimpleNamespace(wait=lambda: None)

    def _fake_reduce_scatter(out, inp, group=None, async_op=False):
        out.copy_(inp[:half] + inp[half:])
        return SimpleNamespace(wait=lambda: None)

    def _fake_batch_p2p(ops):
        send_tensor = next(op.tensor for op in ops if op.op is torch.distributed.isend)
        for op in ops:
            if op.op is torch.distributed.irecv:
                op.tensor.copy_(send_tensor)
        return [SimpleNamespace(wait=lambda: None)]

    with (
        patch.object(torch.distributed, "get_rank", return_value=0),
        patch.object(torch.distributed, "all_gather_into_tensor", side_effect=_fake_all_gather),
        patch.object(torch.distributed, "reduce_scatter_tensor", side_effect=_fake_reduce_scatter),
        patch.object(
            torch.distributed,
            "P2POp",
            side_effect=lambda op, tensor, peer, group=None: SimpleNamespace(
                op=op, tensor=tensor, peer=peer, group=group
            ),
        ),
        patch.object(torch.distributed, "batch_isend_irecv", side_effect=_fake_batch_p2p),
    ):
        out = wave.run_tp2_wave_stack(
            blocks,
            x,
            group=fake_group,
            op=fake_op,
            dense=_fake_dense,
            t_emb=torch.zeros(1, dim),
            combined_indices=idx,
            rope_table=rope,
            cu_seqlens=cu,
            max_seqlen=total,
            packed_total=total,
            mode="wave",
            strict=True,
            p2p=p2p,
        )
    assert out.shape == (total, dim)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("strict", [False, True])
def test_runner_capability_gate_honors_strict(strict, monkeypatch):
    import vllm.distributed

    model = _pipeline()
    wave.apply_minimax_h3_tp2_wave(model, _cfg(npu_tp2_wave_mode="joint", npu_tp2_wave_strict=strict))
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(world_size=1, device_group=None))
    runner = model.transformer._npu_tp2_wave_runner
    kwargs = dict(
        t_emb=torch.zeros(1, 16),
        combined_indices=torch.zeros(16, dtype=torch.long),
        rope_table=torch.zeros(16, 96),
        cu_seqlens=torch.tensor([0, 16], dtype=torch.int32),
        max_seqlen=16,
        packed_total=16,
        num_requests=1,
    )
    if strict:
        with pytest.raises(RuntimeError, match="world_size==2"):
            runner([], torch.zeros(16, 16), **kwargs)
    else:
        assert runner([], torch.zeros(16, 16), **kwargs) is None


def _wave_block(index, backend_name):
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.data import AttentionSpec

    # Use the real backend registry and effective_attention without initializing TP or a device.
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.attn_spec = AttentionSpec(backend=backend_name)
    layer.attn_backend = DiffusionAttentionBackendEnum[backend_name].get_class()
    layer.attention = layer.attn_backend.get_impl_cls()(num_heads=1, head_size=128, softmax_scale=128**-0.5)
    proj = SimpleNamespace(
        weight=torch.empty(1, dtype=torch.bfloat16), bias=None, reduce_results=True, input_is_parallel=True
    )
    norm = SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-5)
    attn = SimpleNamespace(
        attention=layer,
        num_heads=1,
        num_kv_heads=1,
        head_dim=128,
        rot_dim=96,
        qkv_proj=proj,
        out_proj=proj,
        q_norm=norm,
        k_norm=norm,
    )
    return SimpleNamespace(layer_index=index, attn=attn, mlp=SimpleNamespace(fc1=proj, fc2=proj))


@pytest.mark.parametrize(
    ("backends", "scheduled", "strict", "reject_at"),
    [
        pytest.param(["TORCH_SDPA"], False, False, 0, id="forced-sdpa"),
        pytest.param(["TORCH_SDPA"], False, True, 0, id="strict-sdpa"),
        pytest.param(["FLASH_ATTN", "TORCH_SDPA"], False, False, 1, id="mixed"),
        pytest.param(["FLASH_ATTN", "FLASH_ATTN"], True, False, 1, id="scheduled-sdpa"),
        pytest.param(["FLASH_ATTN", "FLASH_ATTN"], True, True, 1, id="strict-scheduled-sdpa"),
        pytest.param(["FLASH_ATTN", "FLASH_ATTN"], False, False, None, id="all-flash"),
    ],
)
@torch.no_grad()
def test_runner_effective_backend(monkeypatch, backends, scheduled, strict, reject_at):
    import vllm.distributed

    from vllm_omni.diffusion.attention import layer
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks

    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(world_size=2, device_group=object()))
    blocks = [_wave_block(i, name) for i, name in enumerate(backends)]
    if scheduled:
        last = blocks[-1].attn.attention
        sdpa = _wave_block(0, "TORCH_SDPA").attn.attention
        last._schedule_configured = True
        last._schedule_candidates = {
            "step": layer.ScheduleCandidate(sdpa.attn_backend, sdpa.attn_spec, sdpa.attention, True)
        }
        monkeypatch.setattr(layer, "get_attention_schedule_profile", lambda: "step")

    model = _pipeline()
    wave.apply_minimax_h3_tp2_wave(model, _cfg(npu_tp2_wave_mode="wave", npu_tp2_wave_strict=strict))
    total = 1024
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, ndim=2, shape=(total, 128))
    q = torch.zeros(total, 1, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(minimax_h3_blocks, "fused_qkv_split_norm_rope", lambda *a, **kw: (q, q, q, None, None))

    def stack(blocks, hidden, *, dense, rope_table, max_seqlen, **kwargs):
        return dense(blocks[0].attn, q, rope_table, max_seqlen)

    mindiesd = ModuleType("mindiesd")
    monkeypatch.setitem(sys.modules, "mindiesd", mindiesd)
    with (
        patch.object(mindiesd, "attention_forward", create=True, side_effect=lambda query, *a, **kw: query) as laser,
        patch.object(wave, "run_tp2_wave_stack", side_effect=stack) as run,
    ):
        runner = model.transformer._npu_tp2_wave_runner
        kwargs = dict(
            t_emb=torch.zeros(1, 128),
            combined_indices=torch.zeros(total, dtype=torch.long),
            rope_table=torch.zeros(total, 96),
            cu_seqlens=torch.tensor([0, total], dtype=torch.int32),
            max_seqlen=total,
            packed_total=total,
            num_requests=1,
        )
        if reject_at is None:
            result = runner(blocks, hidden, **kwargs)
            assert result.shape == (total, 128)
            run.assert_called_once()
            laser.assert_called_once()
            assert laser.call_args.kwargs["op_type"] == "ascend_laser_attention"
            return
        if strict:
            with pytest.raises(RuntimeError, match=rf"block {reject_at}.*SDPA"):
                runner(blocks, hidden, **kwargs)
        else:
            result = runner(blocks, hidden, **kwargs)
            laser.assert_not_called()
            assert result is None
        run.assert_not_called()
        laser.assert_not_called()
