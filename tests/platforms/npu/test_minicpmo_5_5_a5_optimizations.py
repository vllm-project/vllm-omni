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
    chosen_g, _ = greedy(
        logits_eos_top,
        torch.full((2, 4), -1, dtype=torch.long),
        torch.tensor([True, False]),
        uniforms[:2],
    )
    assert chosen_g.tolist() == [3, eos]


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


def test_prepare_request_allow_full_vocab_and_duplex_gate():
    pytest.importorskip("torch_npu")
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models.minicpmo_talker_fused_decode import prepare_request

    eos = 1
    full_vocab_params = ((eos,), eos, (), 0.65, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False)
    talker = SimpleNamespace(
        _request_audio_states={"r1": {"step": 2, "host_condition_seq": 3}},
        _request_host_codec_states={
            "r1": {"step": 2, "history": [10, 20], "params": full_vocab_params, "condition_seq": 3}
        },
        _deferred_cleanup_ids=set(),
        _codec_eos_id=eos,
    )
    info = {"req_id": "r1"}
    assert prepare_request(talker, info, 0, allow_full_vocab=False) is None
    live = prepare_request(talker, info, 0, allow_full_vocab=True)
    assert live is not None
    assert live.request_id == "r1"

    duplex_info = {"req_id": "r1", "native_duplex": True}
    assert prepare_request(talker, duplex_info, 0, allow_full_vocab=True, allow_native_duplex=False) is None
    live_duplex = prepare_request(talker, duplex_info, 0, allow_full_vocab=True, allow_native_duplex=True)
    assert live_duplex is not None and live_duplex.request_id == "r1"

    talker._request_host_codec_states["r1"]["condition_seq"] = 2
    assert prepare_request(talker, duplex_info, 0, allow_full_vocab=True, allow_native_duplex=True) is None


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
    outer.dynamic_sub = _Inner(a=t_inner)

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
    assert outer.t is t_outer and outer.dynamic_sub.a is t_inner and outer.meta_flag == 7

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


def test_causal_vocoder_npu_split_warmup_skips_redundant_primary_tails(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_5_5 import code2wav

    def _run_warmup(is_npu: bool) -> list[tuple[int, bool, bool, int]]:
        recorded: list[tuple[int, bool, bool, int]] = []
        voc = object.__new__(code2wav.CausalVocoder)
        voc.silence_prefix = True
        voc._first_flush_min = 8
        voc._stream_block_frames = 13
        voc.decoder = SimpleNamespace(
            flow=SimpleNamespace(pre_lookahead_len=3),
            bounded_vocoder=SimpleNamespace(),
            cache={},
        )
        voc._start_turn = lambda dec, ref: None
        voc.evict_prompt = lambda cid, ref: None

        def fake_render(dec, pending, flushed, final, *, unit_frames=code2wav.CODES_PER_SECOND):
            recorded.append((len(pending), flushed, final, unit_frames))
            return torch.empty(0)

        voc._render = fake_render
        monkeypatch.setattr(code2wav, "current_omni_platform", SimpleNamespace(is_npu=lambda: is_npu))
        voc._warmup("dummy.wav", variable_chunks=True)
        return recorded

    npu_calls = _run_warmup(True)
    cuda_calls = _run_warmup(False)
    npu_primary_firsts = [c for c in npu_calls if not c[1] and c[3] == 25]
    cuda_primary_firsts = [c for c in cuda_calls if not c[1] and c[3] == 25]
    npu_split_finals = [c for c in npu_calls if c[2]]
    assert len(npu_primary_firsts) == 1
    assert len(cuda_primary_firsts) == 25 * 3
    # 1 primary final (tail=0) + 25 split finals (tail=0..24).
    assert len(npu_split_finals) == 26
