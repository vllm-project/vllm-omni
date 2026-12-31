# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for MiniCPM-o 5.5 Ascend 950 (A5) optimizations."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_full_vocab_device_sampler_matches_reference_penalty_and_eos():
    from vllm_omni.platforms.npu.worker.talker_fused_sampling import make_full_vocab_device_sampler

    torch.manual_seed(0)
    eos = 7
    temp = 0.65
    penalty = 1.05
    logits = torch.randn(4, 32, dtype=torch.float32)
    history = torch.tensor(
        [
            [2, 2, 5, -1, -1, -1],
            [0, 1, 2, 3, 4, 5],
            [-1, -1, -1, -1, -1, -1],
            [7, 7, 7, 10, 10, -1],
        ],
        dtype=torch.long,
    )
    masked = torch.tensor([True, False, True, False], dtype=torch.bool)
    uniforms = torch.tensor([0.0, 0.37, 0.79, 1.0])

    sampler = make_full_vocab_device_sampler(eos=eos, temp=temp, penalty=penalty, device=torch.device("cpu"))
    chosen, guard = sampler(logits, history, masked, uniforms)
    assert not guard.any()

    ref_scores = logits.clone()
    for row in range(logits.shape[0]):
        for tok in history[row].tolist():
            if tok >= 0:
                val = ref_scores[row, tok].item()
                ref_scores[row, tok] = val / penalty if val >= 0 else val * penalty
        if masked[row]:
            ref_scores[row, eos] = float("-inf")
    cdf = (ref_scores.double() / temp).softmax(-1).cumsum(-1)
    ref_chosen = torch.searchsorted(cdf, uniforms[:, None], right=True).squeeze(1).clamp_max(logits.size(1) - 1)
    assert torch.equal(chosen, ref_chosen)

    greedy = make_full_vocab_device_sampler(eos=eos, temp=0.0, penalty=penalty, device=torch.device("cpu"))
    logits_eos_top = torch.zeros(2, 16)
    logits_eos_top[:, eos] = 10.0
    logits_eos_top[:, 3] = 5.0
    chosen_g, guard_g = greedy(
        logits_eos_top,
        torch.full((2, 4), -1, dtype=torch.long),
        torch.tensor([True, False]),
        uniforms[:2],
    )
    assert chosen_g.tolist() == [3, eos]
    assert not guard_g.any()

    # Non-finite logits must raise the numeric guard; non-positive penalty must fail fast.
    bad_logits = logits[:2].clone()
    bad_logits[1, 0] = float("nan")
    _, bad_guard = sampler(bad_logits, history[:2], masked[:2], uniforms[:2])
    assert bad_guard.tolist() == [False, True]
    with pytest.raises(ValueError, match="repetition_penalty"):
        make_full_vocab_device_sampler(eos=eos, temp=temp, penalty=0.0, device=torch.device("cpu"))


def test_sample_with_uniform_clamps_fp16_and_supports_greedy():
    from vllm_omni.model_executor.models.common.nucleus_ras_sampling import sample_with_uniform

    scores = torch.tensor([[10.0, -10.0, -10.0], [-5.0, 2.0, 8.0]], dtype=torch.float16)
    uniforms = torch.tensor([1.0, -1.0], dtype=torch.float32)
    out = sample_with_uniform(scores, uniforms)
    assert out.tolist() == [0, 2]
    assert (out < scores.shape[-1]).all()


def test_a5_fia_contiguous_kv_zero_copy_arena_and_mask_builder():
    from vllm_omni.platforms.npu.models.minicpmo_fused import (
        _a5_fia_contiguous_kv,
        _build_a5_fia_mask,
    )

    storage = torch.randn(2, 16, 4, 40, 8, dtype=torch.float16)
    keys = storage[0, :6, :, :24, :]
    values = storage[1, :6, :, :24, :]
    assert not keys.is_contiguous()

    k_c, v_c, full_k = _a5_fia_contiguous_kv(keys, values)
    assert full_k == 40
    assert k_c.is_contiguous() and v_c.is_contiguous()
    assert k_c.data_ptr() == keys.data_ptr()
    assert v_c.data_ptr() == values.data_ptr()
    assert tuple(k_c.shape) == (6, 4, 40, 8)
    torch.testing.assert_close(k_c[:, :, :24, :], keys)

    t_k = torch.randn(6, 24, 4, 8, dtype=torch.float16).transpose(1, 2)
    t_v = torch.randn(6, 24, 4, 8, dtype=torch.float16).transpose(1, 2)
    k_fb, v_fb, full_fb = _a5_fia_contiguous_kv(t_k, t_v)
    assert full_fb == 24
    assert k_fb.is_contiguous() and v_fb.is_contiguous()
    torch.testing.assert_close(k_fb, t_k)

    keep = torch.ones(1, 1, 10, 24, dtype=torch.bool)
    keep[:, :, :, -4:] = False
    fia_mask = _build_a5_fia_mask(keep, batch=6, q_len=10, live_k=24, full_k=40)
    assert fia_mask is not None
    assert fia_mask.is_contiguous()
    assert fia_mask.dtype == torch.bool
    assert tuple(fia_mask.shape) == (6, 1, 10, 40)
    assert not fia_mask[:, :, :, :20].any()
    assert fia_mask[:, :, :, 20:].all()

    # 2D mask normalizes cleanly to 4D BNSD; oversized mask raises ValueError.
    keep_2d = torch.ones(10, 24, dtype=torch.bool)
    keep_2d[:, -4:] = False
    fia_2d = _build_a5_fia_mask(keep_2d, batch=3, q_len=10, live_k=24, full_k=40)
    assert fia_2d is not None and tuple(fia_2d.shape) == (3, 1, 10, 40)
    assert not fia_2d[:, :, :, :20].any() and fia_2d[:, :, :, 20:].all()
    with pytest.raises(ValueError, match="exceeds live KV length"):
        _build_a5_fia_mask(torch.ones(1, 1, 10, 25, dtype=torch.bool), batch=2, q_len=10, live_k=24, full_k=40)


def test_segmented_att_cache_from_replay_preserves_history_for_trimmed_group_cap():
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import (
        SegmentedAttCache,
        _whole_euler_att_segments,
    )

    cap = 50
    mel_width = 40
    old_frames = 150
    old = (
        torch.arange(old_frames, dtype=torch.float32).view(1, 1, 1, 1, old_frames, 1).expand(1, 2, 1, 2, -1, 4).clone()
    )
    source = torch.full((1, 2, 1, 2, cap + old_frames, 4), 999.0)
    source[..., :mel_width, :] = torch.arange(mel_width, dtype=torch.float32).view(1, 1, 1, 1, mel_width, 1)
    segments = _whole_euler_att_segments(mel_width=mel_width, query_cap=cap, offset=old_frames, keep=(150, 50))
    cache = SegmentedAttCache.from_replay(old, source, segments, mel_width, cap, max_copy_bytes=1024 * 1024)
    assert cache.shape[4] == mel_width + old_frames
    merged = cache.materialize()
    torch.testing.assert_close(merged[..., :mel_width, :], source[..., :mel_width, :])
    torch.testing.assert_close(merged[..., mel_width:, :], old)


def test_duplex_npu_warmup_runs_under_float32_default_dtype(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.model_executor.models.minicpmo_5_5 import code2wav
    from vllm_omni.platforms.npu.models import minicpmo_4_5_code2wav, minicpmo_5_5_code2wav

    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "ref_audio_en.wav").write_bytes(b"RIFF")
    seen_dtypes: list[tuple[str, torch.dtype]] = []

    class _FakeVocoder:
        def __init__(self, *args, **kwargs):
            self.decoder = Mock()

        def _warmup(self, reference, *, variable_chunks=False):
            seen_dtypes.append(("warmup", torch.get_default_dtype()))

    def _fake_enable(decoder, max_graphs, *, hift_fp16=False):
        seen_dtypes.append(("enable", torch.get_default_dtype()))

    monkeypatch.setattr(code2wav, "CausalVocoder", _FakeVocoder)
    monkeypatch.setattr(code2wav, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr(minicpmo_4_5_code2wav, "prepare_code2wav_graph_runtime", lambda: None)
    monkeypatch.setattr(minicpmo_5_5_code2wav, "enable_causal_flow_graphs", _fake_enable)

    stage = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    stage.backend = stage._model_revision = stage._prompt_wav_override = None
    stage.model_path = str(tmp_path)
    stage.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config={
            "code2wav_enable_npu_graph": True,
            "code2wav_max_npu_graphs": 16,
            "tts_warmup_variable_chunks": True,
        },
    )
    with set_default_torch_dtype(torch.bfloat16):
        stage._build_backend()
        assert torch.get_default_dtype() == torch.bfloat16
    assert seen_dtypes == [("enable", torch.float32), ("warmup", torch.float32)]


def test_sample_audio_codes_npu_batch_fallback_leaves_host_states_untouched():
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import (
        MiniCPMO45OmniTTSForConditionalGeneration,
    )

    talker = MiniCPMO45OmniTTSForConditionalGeneration.__new__(MiniCPMO45OmniTTSForConditionalGeneration)
    nn.Module.__init__(talker)
    talker._codec_eos_id = 31
    talker._codec_temperature = 0.65
    talker._codec_top_k = -1
    talker._codec_top_p = 1.0
    talker._codec_repetition_penalty = 1.05
    talker._codec_min_tokens = 0
    talker._codec_max_tokens = 100
    talker._codec_seed = 42
    talker._request_host_codec_states = {}

    logits = torch.randn(2, 32)
    infos = [{"request_id": "r0"}, {"request_id": "r1"}]
    meta = [
        (0, "r0", {"step": 0, "codec_full_bins": {1: 2}}),
        (1, "r1", {"step": 0, "codec_frequency_penalty": 0.2, "codec_full_bins": {3: 4}}),
    ]
    result = talker._sample_audio_codes_npu_batch(logits, infos, meta)
    assert result is None
    assert talker._request_host_codec_states == {}

    # Non-positive repetition_penalty and top_p <= 0 must also decline cleanly.
    for bad_state in (
        {"step": 0, "codec_repetition_penalty": 0.0},
        {"step": 0, "codec_top_p": 0.0},
    ):
        assert talker._sample_audio_codes_npu_batch(logits[:1], infos[:1], [(0, "r0", bad_state)]) is None
    assert talker._request_host_codec_states == {}

    # Out-of-range history IDs are ignored safely without crashing indexing.
    talker._codec_temperature = 0.0
    valid_logits = torch.zeros(1, 32)
    valid_logits[0, 5] = 10.0
    talker._request_host_codec_states["r0"] = {
        "history": [-1, 999, 5],
        "step": 0,
        "finished": False,
        "bins": {},
        "generator": __import__("random").Random(0),
        "condition_seq": None,
        "params": None,
    }
    res = talker._sample_audio_codes_npu_batch(valid_logits, infos[:1], [(0, "r0", {"step": 0})])
    assert res is not None and res[0][0] == 5


def test_blocks_forward_chunk_causal_npu_matches_eager_dit():
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.dit_fused import supports_fused_body
    from vllm_omni.platforms.npu.models.minicpmo_fused import blocks_forward_chunk_causal_npu

    class _Attn(nn.Module):
        def __init__(self, dim: int, heads: int):
            super().__init__()
            self.num_heads = heads
            self.head_dim = dim // heads
            self.to_q = nn.Linear(dim, dim)
            self.to_k = nn.Linear(dim, dim)
            self.to_v = nn.Linear(dim, dim)
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)
            self.proj = nn.Linear(dim, dim)

        def to_heads(self, t: torch.Tensor) -> torch.Tensor:
            b, s, _ = t.shape
            return t.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)

        def forward_chunk(self, x, att_cache=None, mask=None):
            b, s, _ = x.shape
            q = self.q_norm(self.to_heads(self.to_q(x)))
            k = self.k_norm(self.to_heads(self.to_k(x)))
            v = self.to_heads(self.to_v(x))
            if att_cache is not None:
                k_old, v_old = att_cache.chunk(2, dim=-1)
                k = torch.cat([k, k_old], dim=2)
                v = torch.cat([v, v_old], dim=2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return self.proj(out.transpose(1, 2).reshape(b, s, -1)), torch.cat([k, v], dim=-1)

    class _CausalConvBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.block = nn.ModuleList(
                [
                    nn.Identity(),
                    nn.Conv1d(dim, dim, kernel_size=3),
                    nn.Identity(),
                    nn.LayerNorm(dim),
                    nn.Mish(),
                    nn.Identity(),
                    nn.Conv1d(dim, dim, kernel_size=3),
                ]
            )

        def forward_chunk(self, x, cnn_cache=None):
            c1, norm, c2 = self.block[1], self.block[3], self.block[6]
            h1 = x.transpose(1, 2)
            pad1 = h1.new_zeros((h1.shape[0], h1.shape[1], 2)) if cnn_cache is None else cnn_cache[:, : h1.shape[1]]
            cat1 = torch.cat([pad1, h1], dim=2)
            y1 = F.mish(norm(c1(cat1).transpose(1, 2))).transpose(1, 2)
            pad2 = y1.new_zeros((y1.shape[0], y1.shape[1], 2)) if cnn_cache is None else cnn_cache[:, h1.shape[1] :]
            cat2 = torch.cat([pad2, y1], dim=2)
            y2 = c2(cat2).transpose(1, 2)
            new_cache = torch.cat([cat1[:, :, -2:], cat2[:, :, -2:]], dim=1)
            return y2, new_cache

    class _MLP(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim * 2)
            self.act = nn.GELU(approximate="tanh")
            self.fc2 = nn.Linear(dim * 2, dim)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class _Block(nn.Module):
        def __init__(self, dim: int, heads: int):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
            self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
            self.attn = _Attn(dim, heads)
            self.conv = _CausalConvBlock(dim)
            self.mlp = _MLP(dim)
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))

        def forward_chunk(self, x, t, cnn_cache=None, att_cache=None, mask=None):
            mods = self.adaLN_modulation(t).chunk(9, dim=1)
            s_m, sc_m, g_m, s_p, sc_p, g_p, s_c, sc_c, g_c = (m.unsqueeze(1) for m in mods)
            att_out, new_att = self.attn.forward_chunk(self.norm1(x) * (1 + sc_m) + s_m, att_cache, mask)
            x = x + g_m * att_out
            conv_out, new_cnn = self.conv.forward_chunk(self.norm3(x) * (1 + sc_c) + s_c, cnn_cache)
            x = x + g_c * conv_out
            x = x + g_p * self.mlp(self.norm2(x) * (1 + sc_p) + s_p)
            return x, new_cnn, new_att

    class _Final(nn.Module):
        def __init__(self, dim: int, out_dim: int):
            super().__init__()
            self.norm_final = nn.LayerNorm(dim, elementwise_affine=False)
            self.linear = nn.Linear(dim, out_dim)
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

        def forward(self, x, t):
            shift, scale = self.adaLN_modulation(t).chunk(2, dim=1)
            return self.linear(self.norm_final(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))

    class _DiT(nn.Module):
        def __init__(self, in_dim: int, dim: int, out_dim: int, depth: int, heads: int):
            super().__init__()
            self.in_proj = nn.Linear(in_dim, dim)
            self.blocks = nn.ModuleList([_Block(dim, heads) for _ in range(depth)])
            self.final_layer = _Final(dim, out_dim)

    torch.manual_seed(11)
    dim, heads, depth = 16, 2, 2
    est = _DiT(12, dim, 8, depth, heads).eval()
    assert supports_fused_body(est)

    rows, frames, cached = 2, 6, 4
    x = torch.randn(rows, 12, frames)
    t = torch.randn(1, dim).repeat(rows, 1)
    cnn_in = torch.randn(depth, rows, 2 * dim, 2)
    att_in = torch.randn(depth, rows, heads, cached, 2 * (dim // heads))

    ref_cnn = torch.zeros_like(cnn_in)
    ref_att = torch.zeros(depth, rows, heads, frames + cached + 4, 2 * (dim // heads))
    h = est.in_proj(x.transpose(1, 2))
    for i, blk in enumerate(est.blocks):
        h, c_out, a_out = blk.forward_chunk(h, t, cnn_in[i], att_in[i], None)
        ref_cnn[i] = c_out
        ref_att[i][:, :, : a_out.shape[2], :] = a_out
    ref_out = est.final_layer(h, t).transpose(1, 2)

    got_cnn = torch.zeros_like(cnn_in)
    got_att = torch.zeros_like(ref_att)
    got_out = blocks_forward_chunk_causal_npu(est, x, t, None, cnn_in, att_in, got_cnn, got_att)

    torch.testing.assert_close(got_out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_cnn, ref_cnn, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        got_att[:, :, :, : frames + cached], ref_att[:, :, :, : frames + cached], atol=1e-5, rtol=1e-5
    )

    ref_cnn_init = torch.zeros_like(cnn_in)
    ref_att_init = torch.zeros(depth, rows, heads, frames, 2 * (dim // heads))
    h_init = est.in_proj(x.transpose(1, 2))
    for i, blk in enumerate(est.blocks):
        h_init, c_out, a_out = blk.forward_chunk(h_init, t, None, None, None)
        ref_cnn_init[i] = c_out
        ref_att_init[i] = a_out
    ref_out_init = est.final_layer(h_init, t).transpose(1, 2)

    got_cnn_init = torch.zeros_like(cnn_in)
    got_att_init = torch.zeros_like(ref_att_init)
    got_out_init = blocks_forward_chunk_causal_npu(est, x, t, None, None, None, got_cnn_init, got_att_init)
    torch.testing.assert_close(got_out_init, ref_out_init, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_cnn_init, ref_cnn_init, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_att_init, ref_att_init, atol=1e-5, rtol=1e-5)

    # Verify explicit causal attention mask parity across multi-block hoisted mask path.
    causal_mask = torch.ones(1, 1, frames, frames + cached, dtype=torch.bool)
    causal_mask[:, :, :, -2:] = False
    ref_cnn_m = torch.zeros_like(cnn_in)
    ref_att_m = torch.zeros_like(ref_att)
    h_m = est.in_proj(x.transpose(1, 2))
    for i, blk in enumerate(est.blocks):
        h_m, c_out, a_out = blk.forward_chunk(h_m, t, cnn_in[i], att_in[i], causal_mask)
        ref_cnn_m[i] = c_out
        ref_att_m[i][:, :, : a_out.shape[2], :] = a_out
    ref_out_m = est.final_layer(h_m, t).transpose(1, 2)
    got_cnn_m = torch.zeros_like(cnn_in)
    got_att_m = torch.zeros_like(ref_att)
    got_out_m = blocks_forward_chunk_causal_npu(est, x, t, causal_mask, cnn_in, att_in, got_cnn_m, got_att_m)
    torch.testing.assert_close(got_out_m, ref_out_m, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_cnn_m, ref_cnn_m, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        got_att_m[:, :, :, : frames + cached], ref_att_m[:, :, :, : frames + cached], atol=1e-5, rtol=1e-5
    )


def test_whole_euler_multi_width_sets_tail_query_width(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import graphs as graph_module
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.graphs import (
        WholeEulerCFMGraphWrapper,
        _capture_query_width,
    )

    captured: list[tuple[int, int, int]] = []
    stats = {"captures": 0}

    def entry(*, graph_batch, query_cap, offset, **_kw):
        captured.append((graph_batch, query_cap, offset))
        stats["captures"] += 1
        return ("k", graph_batch, query_cap, offset)

    wrapper = SimpleNamespace(
        enabled=True,
        att_slots=0,
        _att_capacity=0,
        offset_bucket_frames=50,
        query_widths=(50, 100),
        _tail_query_width=0,
        _graph_batches=lambda: [1, 2, 4],
        max_graphs=64,
        _cache={},
        _slot_graphs={},
        device=SimpleNamespace(type="npu"),
        dtype=torch.float16,
        _euler_dtype=torch.float32,
        _ensure_graph=entry,
        _precapture_fill=lambda statics: None,
        _stats=stats,
        arena=SimpleNamespace(att_bytes=lambda: 0),
    )
    monkeypatch.setattr(torch.version, "hip", None)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: empty(*args, **{**kwargs, "device": "cpu"}))
    monkeypatch.setattr(graph_module, "_memory_snapshot", lambda device: None)

    count = WholeEulerCFMGraphWrapper.precapture(
        wrapper,
        offsets=(150, 200),
        steady=200,
        channels=4,
        spk_dim=4,
        keep=(150, 50),
        setup_batch_limit=4,
        tail_frames=6,
    )
    assert wrapper._tail_query_width == 106
    assert count == len(captured)
    assert _capture_query_width(30, wrapper.query_widths, wrapper._tail_query_width) == 50
    assert _capture_query_width(100, wrapper.query_widths, wrapper._tail_query_width) == 100
    assert _capture_query_width(106, wrapper.query_widths, wrapper._tail_query_width) == 106
    assert {w for _, w, o in captured if o > 0} == {50, 100, 106}


@pytest.mark.parametrize("mode", ["turn", "duplex"])
def test_minicpmo_5_5_950dt_deploy_config(monkeypatch, mode):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", mode)
    deploy = load_deploy_config(get_deploy_config_path("minicpmo_5_5_950dt.yaml"))
    resolved = _apply_platform_overrides(deploy, platform="npu")
    assert resolved.session_mode == mode
    assert resolved.stages[0].tensor_parallel_size == 1
    assert resolved.cuda_mps is False
    assert resolved.stages[0].skip_mm_profiling is True
    talker_hf = resolved.stages[1].engine_extras["hf_overrides"]
    assert talker_hf["rope_parameters"]["rope_type"] == "default"
    assert talker_hf["text_config"]["rope_parameters"]["mrope_section"] is None
    if mode == "turn":
        extra = resolved.connectors["connector_of_shared_memory"]["extra"]
        assert extra["enable_hift_graph"] and extra["enable_cfm_graph"]
        assert extra["cfm_npu_float16"] is True
        assert extra["cfm_graph_capture_frames"] == [50, 100]
        assert extra["hift_graph_width_bucket"] == 50
        assert extra["micro_batch_size"] == 16
        assert resolved.stages[0].engine_extras["speculative_config"]["num_speculative_tokens"] == 5
        assert resolved.stages[0].engine_extras["additional_config"]["minicpmo_turn_greedy_verbatim_verify"] is True
        assert resolved.stages[1].engine_extras["additional_config"]["fused_batch_decode"] is True
        assert resolved.stages[2].devices == "1,1,1"
        assert resolved.stages[2].num_replicas == 3
        assert resolved.stages[2].engine_extras["additional_config"]["code2wav_enable_npu_graph"] is True
        assert resolved.stages[2].engine_extras["additional_config"]["generation_first_chunk_express"] is True
    else:
        assert resolved.duplex_session.max_sessions == 16
        s0_cfg = resolved.stages[0].engine_extras["additional_config"]
        assert s0_cfg["minicpmo_duplex_max_prefill_admissions"] == 4
        assert s0_cfg["minicpmo_duplex_pd_decode_budget"] == 8
        assert s0_cfg["minicpmo_duplex_prefill_graphs"] is True
        assert s0_cfg["minicpmo_duplex_sampling_graphs"] is False
        assert resolved.stages[0].engine_extras["hf_overrides"]["duplex_audio_encoder_pinned_h2d"] is True
        assert talker_hf["duplex_talker_backbone_graph"] is False
        assert resolved.stages[0].engine_extras["kv_cache_memory_bytes"] == 5 * 1024**3
        assert resolved.stages[1].engine_extras["additional_config"]["fused_batch_decode"] is True
        assert resolved.stages[2].devices == "1,1"
        assert resolved.stages[2].num_replicas == 2
        vocoder = resolved.stages[2].engine_extras["additional_config"]
        assert vocoder["tts_flow_fp16"] is True
        assert vocoder["tts_hift_fp16"] is True
        assert vocoder["tts_cache_setup"] is True
        assert vocoder["tts_flow_steps"] == 10
        assert vocoder["code2wav_enable_npu_graph"] is True
        assert vocoder["code2wav_max_npu_graphs"] == 64
        assert vocoder["tts_warmup_variable_chunks"] is True


def test_npu_prefill_graphs_helpers_preserve_dynamic_attrs_and_gdn_snapshot(monkeypatch):
    from dataclasses import dataclass

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex import prefill as prefill_mod

    @dataclass
    class _Inner:
        a: torch.Tensor

    @dataclass
    class _Outer:
        t: torch.Tensor
        meta_flag: int = 7

    t_outer = torch.tensor([1, 2, 3])
    t_inner = torch.tensor([4, 5])
    outer = _Outer(t=t_outer)
    vars(outer)["dynamic_sub"] = _Inner(a=t_inner)

    # Test _iter_attr_items + _rebuild_with_static preserving dynamic __dict__ attributes.
    items = dict(prefill_mod._iter_attr_items(outer))
    assert "t" in items and "dynamic_sub" in items
    spec = (("t", "tensor", 0), ("dynamic_sub", "dc", (("a", "tensor", 1),)))
    s0 = torch.tensor([10, 20, 30])
    s1 = torch.tensor([40, 50])
    rebuilt = prefill_mod._rebuild_with_static(outer, spec, (s0, s1), extra_updates={"meta_flag": 99})
    assert rebuilt.t is s0
    assert rebuilt.dynamic_sub.a is s1
    assert rebuilt.meta_flag == 99
    assert outer.t is t_outer and vars(outer)["dynamic_sub"].a is t_inner and outer.meta_flag == 7

    # Test _snapshot_gdn_states / _restore_gdn_states with nested kv_cache lists.
    conv_cache = torch.arange(24, dtype=torch.float32).view(4, 6)
    ssm_cache = torch.arange(100, 124, dtype=torch.float32).view(4, 6)
    fake_layer = SimpleNamespace(kv_cache=[[conv_cache, ssm_cache]])
    fake_cfg = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"gdn.0": fake_layer}))
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: fake_cfg)
    gdn_meta = object.__new__(GDNAttentionMetadata)
    idx, saved = prefill_mod._snapshot_gdn_states({"gdn.0": gdn_meta}, 0, torch.tensor([1, 3]))
    assert len(saved) == 2
    conv_cache[1].fill_(-1.0)
    ssm_cache[3].fill_(-2.0)
    prefill_mod._restore_gdn_states(idx, saved)
    assert torch.equal(conv_cache[1], torch.arange(6, 12, dtype=torch.float32))
    assert torch.equal(ssm_cache[3], torch.arange(118, 124, dtype=torch.float32))

    # _NPUPrefillGraphs._replay must preserve dynamic attributes on static_meta entries.
    seen_meta: list[dict[str, _Outer]] = []

    class _FakeGraph:
        def resolve_tasks(self, src):
            seen_meta.append(src)
            return "resolved"

        def replay(self):
            pass

        def update(self, stream, resolved):
            assert resolved == "resolved"

    static_layer_meta = _Outer(t=s0, meta_flag=7)
    vars(static_layer_meta).update(seq_lens_list=[4], custom_dynamic="kept")
    live_layer_meta = SimpleNamespace(seq_lens_list=[9])
    graphs = prefill_mod._NPUPrefillGraphs()
    graphs._update_stream = SimpleNamespace(wait_stream=lambda stream: None)
    entry = prefill_mod._NPUPrefillEntry(
        graph=_FakeGraph(),
        static_buffers=(),
        static_meta={"attn.0": static_layer_meta},
        ascend_layers=("attn.0",),
        output=torch.tensor([1.0, 2.0]),
    )
    out = graphs._replay(entry, {"attn.0": live_layer_meta}, lambda m: m, stream="cur")
    assert torch.equal(out, torch.tensor([1.0, 2.0]))
    updated_meta = vars(seen_meta[0]["attn.0"])
    assert updated_meta["seq_lens_list"] == [9]
    assert updated_meta["custom_dynamic"] == "kept"
    assert vars(static_layer_meta)["seq_lens_list"] == [4]


def test_npu_prefill_graphs_verify_every_captured_shape_and_disable_on_mismatch(monkeypatch):
    import contextlib
    import sys
    import types
    from dataclasses import dataclass

    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex import prefill as prefill_mod

    class _FakeAttnState:
        ChunkedPrefill = "ChunkedPrefill"
        PrefillCacheHit = "PrefillCacheHit"

    @dataclass
    class _FakeAscendMetadata:
        num_actual_tokens: int
        causal: bool
        attn_state: str
        num_prefills: int
        num_decodes: int
        num_decode_tokens: int
        actual_seq_lengths_q: list[int]
        pcp_partitioned: bool
        diffusion_causal: object
        block_tables: torch.Tensor
        slot_mapping: torch.Tensor
        attn_mask: torch.Tensor
        seq_lens_list: list[int]

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, other):
            pass

    captured_graphs: list[object] = []

    class _FakeUpdatableGraph:
        def __init__(self):
            self.tasks = [object()]
            self.replays = 0
            self.reset_called = False
            self._replay_fn = None
            captured_graphs.append(self)

        def resolve_tasks(self, src):
            return src

        def replay(self):
            self.replays += 1
            if self._replay_fn is not None:
                self._replay_fn()

        def update(self, stream, resolved):
            pass

        def reset(self):
            self.reset_called = True

    class _FakeNPU:
        @staticmethod
        def graph_pool_handle():
            return "pool"

        @staticmethod
        def is_current_stream_capturing():
            return False

        @staticmethod
        def current_stream(device=None):
            return _FakeStream(device)

        Stream = _FakeStream

        @staticmethod
        @contextlib.contextmanager
        def stream(s):
            yield

        @staticmethod
        @contextlib.contextmanager
        def graph(g, **kw):
            yield

    extra_ctx = SimpleNamespace(capturing=False)
    fake_ascend_root = types.ModuleType("vllm_ascend")
    fake_extra_mod = types.ModuleType("vllm_ascend.ascend_forward_context")
    fake_extra_mod._EXTRA_CTX = extra_ctx
    fake_attn_mod = types.ModuleType("vllm_ascend.attention.attention_v1")
    fake_attn_mod.AscendAttentionState = _FakeAttnState
    fake_attn_mod.AscendMetadata = _FakeAscendMetadata
    fake_ug_mod = types.ModuleType("vllm_ascend.compilation.updatable_graph")
    fake_ug_mod.ContextSource = lambda meta: meta
    fake_ug_mod.UpdatableGraph = _FakeUpdatableGraph
    for mod_name, mod in (
        ("vllm_ascend", fake_ascend_root),
        ("vllm_ascend.ascend_forward_context", fake_extra_mod),
        ("vllm_ascend.attention", types.ModuleType("vllm_ascend.attention")),
        ("vllm_ascend.attention.attention_v1", fake_attn_mod),
        ("vllm_ascend.compilation", types.ModuleType("vllm_ascend.compilation")),
        ("vllm_ascend.compilation.updatable_graph", fake_ug_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    monkeypatch.setattr(torch, "npu", _FakeNPU, raising=False)
    monkeypatch.setattr(prefill_mod, "_is_npu_tensor", lambda v: isinstance(v, torch.Tensor))

    gdn_state = torch.zeros(2, 4, dtype=torch.float32)
    fake_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"gdn.0": SimpleNamespace(kv_cache=[[gdn_state]])})
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: fake_cfg)

    cur_ctx = [None]
    monkeypatch.setattr(prefill_mod, "get_forward_context", lambda: cur_ctx[0])

    @contextlib.contextmanager
    def _override_ctx(new_ctx):
        prev = cur_ctx[0]
        cur_ctx[0] = new_ctx
        try:
            yield
        finally:
            cur_ctx[0] = prev

    monkeypatch.setattr(prefill_mod, "override_forward_context", _override_ctx)

    corrupt_capture_lengths: set[int] = set()
    eager_calls: list[int] = []

    def model(*, input_ids=None, positions=None, inputs_embeds=None):
        n = int(inputs_embeds.shape[0])
        gdn_state[0].add_(1.0)
        out = inputs_embeds + gdn_state[0].unsqueeze(0)
        if extra_ctx.capturing:
            if n in corrupt_capture_lengths:
                out = out + 10.0
            saved_out = out
            graph = captured_graphs[-1]

            def _replay_fn(e=inputs_embeds, o=saved_out, bad=n in corrupt_capture_lengths):
                gdn_state[0].add_(1.0)
                o.copy_(e + gdn_state[0].unsqueeze(0) + (10.0 if bad else 0.0))

            graph._replay_fn = _replay_fn
        elif cur_ctx[0] is live_ctx[0]:
            eager_calls.append(n)
        return out

    live_ctx = [None]
    attn_mask = torch.zeros(1, 1, 16, 16)

    def _make_step(tokens: int, fill_val: float):
        embeds = torch.full((tokens, 4), fill_val, dtype=torch.float32)
        positions = torch.arange(tokens, dtype=torch.long)
        ascend_meta = _FakeAscendMetadata(
            num_actual_tokens=tokens,
            causal=True,
            attn_state=_FakeAttnState.ChunkedPrefill,
            num_prefills=1,
            num_decodes=0,
            num_decode_tokens=0,
            actual_seq_lengths_q=[tokens],
            pcp_partitioned=False,
            diffusion_causal=None,
            block_tables=torch.zeros(1, 1, dtype=torch.int32),
            slot_mapping=torch.arange(tokens, dtype=torch.long),
            attn_mask=attn_mask,
            seq_lens_list=[tokens],
        )
        gdn_meta = object.__new__(GDNAttentionMetadata)
        vars(gdn_meta).update(
            num_actual_tokens=tokens,
            num_prefills=1,
            num_prefill_tokens=tokens,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            checkpoint=None,
            flashinfer_checkpoint_plan=None,
            aiter_prefill_metadata=None,
            write_pos_d=None,
            is_flush_d=None,
            replayssm_seq_lens_d=None,
            non_spec_decode_metadata=None,
            spec_decode_metadata=None,
            prefill_state_indices=torch.tensor([0], dtype=torch.int32),
            non_spec_prefill_metadata=SimpleNamespace(
                chunk=SimpleNamespace(
                    cu_seqlens_host=[0, tokens],
                    chunk_indices_chunk32_host=[0],
                    chunk_indices_chunk64_host=[0],
                    keep_meta=None,
                    head_sharded_pcp=False,
                    num_decodes=0,
                )
            ),
        )
        ctx = SimpleNamespace(
            attn_metadata={"attn.0": ascend_meta, "gdn.0": gdn_meta},
            slot_mapping={"attn.0": torch.arange(tokens, dtype=torch.long)},
            is_padding=None,
            dp_metadata=None,
            ubatch_slices=None,
            virtual_engine=0,
        )
        cur_ctx[0] = live_ctx[0] = ctx
        return embeds, positions

    graphs = prefill_mod._NPUPrefillGraphs()

    # Shape 1 (length=4): 2 warmups return None; 3rd captures + verifies against eager; 4th replays from cache.
    for _ in range(2):
        assert graphs.run(model, *_make_step(4, 1.0)) is None
    gdn_state.zero_()
    out4_cap = graphs.run(model, *_make_step(4, 1.0))
    assert eager_calls == [4]
    assert len(graphs._graphs) == 1
    assert torch.equal(out4_cap, torch.full((4, 4), 2.0))
    assert torch.equal(gdn_state[0], torch.full((4,), 1.0))

    out4_rep = graphs.run(model, *_make_step(4, 3.0))
    assert eager_calls == [4]  # served from cache without eager comparison
    assert torch.equal(out4_rep, torch.full((4, 4), 5.0))
    assert captured_graphs[0].replays == 2

    # Shape 2 (length=8): must ALSO run eager verification before caching (not skipped after shape 1).
    for _ in range(2):
        assert graphs.run(model, *_make_step(8, 2.0)) is None
    gdn_state.zero_()
    out8_cap = graphs.run(model, *_make_step(8, 2.0))
    assert eager_calls == [4, 8]
    assert len(graphs._graphs) == 2
    assert torch.equal(out8_cap, torch.full((8, 4), 3.0))
    assert torch.equal(gdn_state[0], torch.full((4,), 1.0))

    out8_rep = graphs.run(model, *_make_step(8, 5.0))
    assert eager_calls == [4, 8]
    assert torch.equal(out8_rep, torch.full((8, 4), 7.0))
    assert captured_graphs[1].replays == 2

    # Shape 3 (length=12): parity mismatch disables graphs, resets entries, and returns valid eager output.
    corrupt_capture_lengths.add(12)
    for _ in range(2):
        assert graphs.run(model, *_make_step(12, 1.0)) is None
    gdn_state.zero_()
    out12 = graphs.run(model, *_make_step(12, 1.0))
    assert eager_calls == [4, 8, 12]
    assert torch.equal(out12, torch.full((12, 4), 2.0))
    assert torch.equal(gdn_state[0], torch.full((4,), 1.0))
    assert graphs._disabled is True
    assert not graphs._graphs
    assert all(g.reset_called for g in captured_graphs)
    assert graphs.run(model, *_make_step(4, 1.0)) is None


def test_patch_causal_conv_and_enable_causal_flow_graphs_a5_gate(monkeypatch):
    from vllm_omni.platforms.npu.models import minicpmo_5_5_code2wav

    class CausalConv1d(nn.Conv1d):
        def __init__(self, c: int, k: int, causal_type: str = "left"):
            super().__init__(c, c, k, padding=0)
            self.causal_padding = k - 1
            self.causal_type = causal_type
            self.cached_calls = 0

        def forward(self, x, cache=None):
            if cache is None or cache.size(2) == 0:
                pad = torch.zeros(x.size(0), x.size(1), self.causal_padding).to(x)
                x = torch.cat([pad, x], dim=2) if self.causal_type == "left" else torch.cat([x, pad], dim=2)
                return nn.Conv1d.forward(self, x)
            self.cached_calls += 1
            return nn.Conv1d.forward(self, torch.cat([cache, x], dim=2))

    conv_left = CausalConv1d(4, 3, "left").eval()
    conv_right = CausalConv1d(4, 3, "right").eval()
    x = torch.randn(1, 4, 6)
    ref_left = conv_left(x)
    ref_right = conv_right(x)
    container = nn.Sequential(conv_left, conv_right)
    minicpmo_5_5_code2wav._patch_causal_conv_for_npu_graph(container)
    assert conv_left._npu_graph_pad_patched and conv_right._npu_graph_pad_patched
    torch.testing.assert_close(conv_left(x), ref_left)
    torch.testing.assert_close(conv_right(x), ref_right)
    cache = torch.randn(1, 4, 2)
    conv_left(x, cache=cache)
    assert conv_left.cached_calls == 1

    # Verify enable_causal_flow_graphs gates causal HiFT NPUGraph and last_chunk replay on is_a5.
    monkeypatch.setattr(minicpmo_5_5_code2wav.NPUExactGraphRunner, "is_supported", staticmethod(lambda: True))
    for a5_flag in (False, True):
        monkeypatch.setattr(minicpmo_5_5_code2wav, "is_a5", lambda device=None, _a5=a5_flag: _a5)

        class _Hift(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_pre = nn.Conv1d(4, 4, 3)
                self.stft_window = torch.hann_window(16)
                self.istft_params = {"n_fft": 16, "hop_len": 4}

            def decode(self, mel, source, finalize=True):
                return mel

        flow = SimpleNamespace(
            encoder=nn.Identity(),
            decoder=SimpleNamespace(estimator=SimpleNamespace(t_embedder=SimpleNamespace(frequency_embedding_size=8))),
            inference_chunk=lambda **kw: None,
        )
        decoder = SimpleNamespace(
            flow=flow,
            device=torch.device("cpu"),
            float16=False,
            hift=_Hift(),
            bounded_vocoder=SimpleNamespace(block_frames=16),
        )
        minicpmo_5_5_code2wav.enable_causal_flow_graphs(decoder, max_graphs=12, hift_fp16=False)
        if a5_flag:
            assert decoder.bounded_vocoder.block_frames == 50
            assert decoder._npu_hift_runner.max_graphs == 12
        else:
            assert decoder.bounded_vocoder.block_frames == 16
            assert not hasattr(decoder, "_npu_hift_runner")


def test_install_sliced_prompt_logprobs_cpu(monkeypatch):
    from collections import defaultdict

    import numpy as np
    from vllm.v1.outputs import LogprobsTensors

    from tests.platforms.npu.test_npu_bound_kv_transfer_cpu import (
        _install_vllm_ascend_stubs,
        _load_isolated_npu_runner_module,
    )

    _install_vllm_ascend_stubs(monkeypatch)
    runner_mod = _load_isolated_npu_runner_module(monkeypatch)

    orig_calls: list[int] = []
    logits_rows_seen: list[int] = []

    def fake_get_plp_token_ids(num_tokens, qsl, idx_map, num_computed, all_token_ids):
        return torch.arange(num_tokens, dtype=torch.long)

    def fake_compute_with_chunking(tok_ids, hidden, logits_fn, max_num, mode):
        logits_rows_seen.append(int(hidden.shape[0]))
        logits_fn(hidden)
        width = 4 if max_num == -1 else max_num + 1
        n = int(tok_ids.shape[0])
        return (
            tok_ids[:, None].expand(n, width).clone(),
            torch.zeros((n, width), dtype=torch.float32),
            torch.ones(n, dtype=torch.long),
        )

    import vllm.v1.worker.gpu.sample.prompt_logprob as plp_mod

    monkeypatch.setattr(plp_mod, "get_prompt_logprobs_token_ids", fake_get_plp_token_ids)
    monkeypatch.setattr(plp_mod, "compute_prompt_logprobs_with_chunking", fake_compute_with_chunking)

    def original(*args, **kwargs):
        orig_calls.append(1)
        return {"orig": True}

    def make_worker():
        worker = SimpleNamespace(
            uses_prompt_logprobs=np.array([True, True]),
            num_prompt_logprobs=np.array([1, 1]),
            prompt_logprob_start=np.array([3, 0]),
            in_progress_prompt_logprobs=defaultdict(list),
            logprobs_mode="raw_logprobs",
            compute_prompt_logprobs=original,
        )
        runner_mod._install_sliced_prompt_logprobs(worker)
        return worker

    # 1) Suffix slicing only scores rows [plp_start, end_idx-1) and leaves no leaked dict keys.
    worker = make_worker()
    batch = SimpleNamespace(
        req_ids=["r0"],
        idx_mapping_np=np.array([0]),
        idx_mapping=torch.tensor([0]),
        num_computed_prefill_tokens_np=np.array([0]),
        prefill_len_np=np.array([6]),
        num_scheduled_tokens=np.array([6]),
        query_start_loc_np=np.array([0, 6]),
        query_start_loc=torch.tensor([0, 6]),
        num_tokens=6,
    )
    out = worker.compute_prompt_logprobs(lambda h: h, torch.zeros((6, 4)), batch, None, None, np.array([6, 6]))
    assert logits_rows_seen == [2]  # indices 3, 4 (5 excluded for unchunked last token)
    assert "r0" in out and isinstance(out["r0"], LogprobsTensors)
    assert out["r0"].logprob_token_ids.shape == (2, 2)
    assert list(worker.in_progress_prompt_logprobs.keys()) == []

    # 2) Chunked prefill accumulates in_progress across chunks and pops cleanly on final chunk.
    chunk1 = SimpleNamespace(
        req_ids=["r0"],
        idx_mapping_np=np.array([0]),
        idx_mapping=torch.tensor([0]),
        num_computed_prefill_tokens_np=np.array([0]),
        prefill_len_np=np.array([6]),
        num_scheduled_tokens=np.array([4]),
        query_start_loc_np=np.array([0, 4]),
        query_start_loc=torch.tensor([0, 4]),
        num_tokens=4,
    )
    res1 = worker.compute_prompt_logprobs(lambda h: h, torch.zeros((4, 4)), chunk1, None, None, np.array([6, 6]))
    assert res1 == {}
    assert "r0" in worker.in_progress_prompt_logprobs
    chunk2 = SimpleNamespace(
        req_ids=["r0"],
        idx_mapping_np=np.array([0]),
        idx_mapping=torch.tensor([0]),
        num_computed_prefill_tokens_np=np.array([4]),
        prefill_len_np=np.array([6]),
        num_scheduled_tokens=np.array([2]),
        query_start_loc_np=np.array([0, 2]),
        query_start_loc=torch.tensor([0, 2]),
        num_tokens=2,
    )
    res2 = worker.compute_prompt_logprobs(lambda h: h, torch.zeros((2, 4)), chunk2, None, None, np.array([6, 6]))
    assert "r0" in res2 and res2["r0"].logprob_token_ids.shape == (2, 2)
    assert "r0" not in worker.in_progress_prompt_logprobs

    # 3) Mixed num_prompt_logprobs (-1 and >=0) falls back to original without corruption.
    worker_mix = make_worker()
    worker_mix.num_prompt_logprobs = np.array([-1, 1])
    worker_mix.prompt_logprob_start = np.array([2, 2])
    mix_batch = SimpleNamespace(
        req_ids=["r0", "r1"],
        idx_mapping_np=np.array([0, 1]),
        idx_mapping=torch.tensor([0, 1]),
        num_computed_prefill_tokens_np=np.array([0, 0]),
        prefill_len_np=np.array([5, 5]),
        num_scheduled_tokens=np.array([5, 5]),
        query_start_loc_np=np.array([0, 5, 10]),
        query_start_loc=torch.tensor([0, 5, 10]),
        num_tokens=10,
    )
    mix_out = worker_mix.compute_prompt_logprobs(
        lambda h: h, torch.zeros((10, 4)), mix_batch, None, None, np.array([5, 5])
    )
    assert mix_out == {"orig": True}
    assert len(orig_calls) == 1
