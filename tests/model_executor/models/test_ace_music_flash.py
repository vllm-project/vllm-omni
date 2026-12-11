# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for ACE-Music-V1-Flash math parity, streaming timeline, and stage wiring."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.model_executor.models.ace_music_flash.audio_decoder import SpecDecoder
from vllm_omni.model_executor.models.ace_music_flash.dit_model import FlowText2Music
from vllm_omni.model_executor.models.ace_music_flash.dit_noise import seeded_noise
from vllm_omni.model_executor.models.ace_music_flash.dit_sampling import flow_sample
from vllm_omni.model_executor.models.ace_music_flash.timeline import (
    CODEC_TAIL,
    CONTEXT,
    HOP,
    SAMPLES_PER_FRAME,
    Timeline,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _IdentityTower(nn.Module):
    def positions(self, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(length, dtype=dtype)
        return t, t

    def forward(self, hidden: torch.Tensor, positions, reverse=None, audio_start=None) -> torch.Tensor:
        del positions, reverse, audio_start
        return hidden


def test_flow_text2music_folded_hoisted_matches_naive() -> None:
    torch.manual_seed(0)
    hidden = 32
    text_width = 16
    state = {
        "embeddings.mask_embed.weight": torch.randn(4, hidden),
        "embeddings.time_embed.weight": torch.randn(128, hidden),
        "embeddings.ace_music_token_embed.weight": torch.randn(64, 16),
    }
    model = FlowText2Music(hidden, text_width, state).eval()
    model.transformer = _IdentityTower()
    for p in model.parameters():
        nn.init.normal_(p, std=0.1)
    model.build_fused_projections()

    length = 12
    value = torch.randn(length, 128)
    source = torch.randn(length, 128)
    chunk_mask = torch.ones(length, dtype=torch.long)
    music_tokens = torch.randint(0, 64, (length,))
    time = torch.tensor([0.5])
    prompt = torch.randn(1, 5, text_width)
    lyric = torch.randn(1, 7, text_width)

    # Naive reference path (exact upstream FlowText2Music formula)
    pos = torch.arange(length)
    table = model.embeddings.time_embed
    marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
    audio_4d = torch.cat(
        [model.target_proj(value), model.src_proj(source), model.embeddings.mask_embed(chunk_mask), table(marks)],
        dim=-1,
    )
    audio_h = F.linear(audio_4d, model.proj_in.weight[:, :, 0], model.proj_in.bias)
    audio_h = audio_h + model.embeddings.ace_music_token_proj(model.embeddings.ace_music_token_embed(music_tokens))
    depatched = F.linear(audio_h, model.proj_out.weight[:, :, 0].T, model.proj_out.bias)
    expected = model.flow_head(depatched)

    prepared = model.prepare_window(source, chunk_mask, music_tokens, prompt, lyric)
    cos, sin = prepared.positions
    actual = model.forward_step(
        value,
        time,
        prepared.prefix_tokens,
        prepared.static_audio_bias,
        cos,
        sin,
        prepared.reverse,
        prepared.audio_start,
    )
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_spec_decoder_batched_stereo_matches_serial() -> None:
    torch.manual_seed(1)
    model = SpecDecoder(C0=4, D=128, n_fft=4096).eval()

    x = torch.randn(2, 128, 2)
    with torch.inference_mode():
        l_opt, r_opt = model(x)
        # Compare against direct serial left/right branch execution.
        z = model.bottleneck_block(x)
        b, _, t_out = z.shape
        z = model.pre_split_block(z.reshape(b, 8 * model.C0, 8, t_out).permute(0, 1, 3, 2))
        z_left, z_right = torch.chunk(z, 2, dim=1)
        l_ref, r_ref = model._branch(z_left), model._branch(z_right)
    assert torch.allclose(l_opt, l_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(r_opt, r_ref, atol=1e-5, rtol=1e-5)


def test_timeline_streaming_windows_and_delta_continuity() -> None:
    tl = Timeline(redo=16, fixed_window=False, device="cpu")
    assert tl.next_window(100, closed=False) is None

    w0 = tl.next_window(CONTEXT, closed=False)
    assert w0 is not None
    assert (w0.start, w0.end, w0.overlap, w0.redo, w0.final) == (0, CONTEXT, 0, 0, False)

    lat0 = torch.randn(w0.length, 128)
    pcm0 = torch.randn(w0.length * SAMPLES_PER_FRAME - CODEC_TAIL, 2)
    begin0, delta0 = tl.accept(w0, lat0, pcm0, pcm_start=0, codec_tail=CODEC_TAIL)
    assert begin0 == 0
    assert delta0.shape == (0, 2)  # first 256 frames held back as editable overlap

    w1 = tl.next_window(CONTEXT + HOP, closed=False)
    assert w1 is not None
    assert (w1.start, w1.end, w1.overlap, w1.redo, w1.final) == (0, CONTEXT + HOP, CONTEXT, 16, False)
    lat1 = torch.cat([lat0[: w1.locked], torch.randn(w1.length - w1.locked, 128)], dim=0)
    pcm1 = torch.randn(w1.length * SAMPLES_PER_FRAME - CODEC_TAIL, 2)
    begin1, delta1 = tl.accept(w1, lat1, pcm1, pcm_start=0, codec_tail=CODEC_TAIL)
    assert begin1 == 0
    assert delta1.shape == (HOP * SAMPLES_PER_FRAME, 2)

    w2 = tl.next_window(CONTEXT + HOP + 64, closed=True)
    assert w2 is not None and w2.final is True
    assert w2.start == HOP and w2.end == CONTEXT + HOP + 64


def test_seeded_noise_deterministic_and_finite() -> None:
    n1 = seeded_noise(64, 123456)
    n2 = seeded_noise(64, 123456)
    assert n1.shape == (64, 128)
    assert torch.equal(n1, n2)
    assert torch.isfinite(n1).all()


def test_flow_sample_ab3_and_euler_exact_linear_ode() -> None:
    # Constant velocity v(t) = noise - x_target integrates exactly in both Euler and AB3.
    torch.manual_seed(7)
    noise = torch.randn(8, 128)
    target = torch.randn(8, 128)
    const_v = noise - target

    def predict(_x0, _eps, _t, _t_tensor):
        return const_v

    out_euler = flow_sample("euler", predict, noise, steps=4, shift=1.0)
    out_ab3 = flow_sample("ab3", predict, noise, steps=6, shift=1.0)
    assert torch.allclose(out_euler, target, atol=1e-4)
    assert torch.allclose(out_ab3, target, atol=1e-4)


def test_ar2acoustic_async_chunk_and_meta_struct() -> None:
    from vllm_omni.model_executor.stage_input_processors.ace_music_flash import ar2acoustic_async_chunk

    tm = SimpleNamespace(request_payload={})
    first_tok = 248077
    sp = SimpleNamespace(
        seed=99,
        extra_args={
            "ace_stage": "music",
            "ace_music_token_start": first_tok,
            "ace_music_token_end": first_tok + 32767,
        },
    )
    req = SimpleNamespace(
        external_req_id="req-1",
        sampling_params=sp,
        additional_information={
            "ace_condition_json": ['{"caption":"rock","lyrics":"[Instrumental]","duration_seconds":30}']
        },
        output_token_ids=[first_tok + i for i in range(100)],
        is_finished=lambda: False,
    )
    assert ar2acoustic_async_chunk(tm, None, req, is_finished=False) is None

    req.output_token_ids = [first_tok + i for i in range(CONTEXT)]
    payload0 = ar2acoustic_async_chunk(tm, None, req, is_finished=False)
    assert payload0 is not None
    assert payload0.codes is not None and payload0.codes.audio is not None
    assert tuple(payload0.codes.audio.shape) == (CONTEXT, 1)
    assert payload0.meta is not None
    assert payload0.meta.chunk_seq == 0
    assert payload0.meta.num_processed_tokens == 0
    assert payload0.meta.ace_condition_json is not None

    req.output_token_ids = [first_tok + i for i in range(CONTEXT + 10)]
    payload1 = ar2acoustic_async_chunk(tm, None, req, is_finished=True)
    assert payload1 is not None
    assert payload1.codes is not None and payload1.codes.audio is not None
    assert tuple(payload1.codes.audio.shape) == (10, 1)
    assert payload1.meta is not None and payload1.meta.last_chunk is True


def test_loop_lm_topology_injection_and_cleanup(tmp_path) -> None:
    from vllm_omni.model_executor.models.ace_music_flash.loop_lm import (
        AceMusicFlashARForConditionalGeneration,
        _resolve_injection_path,
        expanded_layer_types,
        inject_loop_boundary,
        logical_layers,
    )

    assert len(logical_layers(depth=2)) == 32
    assert logical_layers(depth=2)[8:24] == tuple(range(8, 16)) * 2
    assert len(expanded_layer_types(depth=2)) == 32
    assert expanded_layer_types(depth=2).count("full_attention") == 8

    torch.manual_seed(3)
    state = torch.randn(4, 16)
    decay = torch.full((16,), 0.5)
    write = torch.randn(4, 16)
    out_add = inject_loop_boundary(state, decay, write, epsilon=None)
    assert torch.allclose(out_add, state * decay + write)
    out_ortho = inject_loop_boundary(state, decay, write, epsilon=1e-6)
    # Orthogonal component along write is removed before adding write back.
    residual = out_ortho - write
    dot = (residual * write).sum(dim=-1)
    assert torch.allclose(dot, torch.zeros_like(dot), atol=1e-4)

    # Missing loop/weights.safetensors must fail explicitly (never silently fall back).
    missing_cfg = SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path), hf_config=SimpleNamespace()))
    with pytest.raises(FileNotFoundError):
        _resolve_injection_path(missing_cfg)

    # Final-visit hook releases cached loop activation tensors immediately.
    dummy = SimpleNamespace(
        ortho_eps=None,
        injection_decay=torch.ones(4),
        _loop_write=torch.ones(2, 4),
        _loop_anchor_f32=torch.ones(2, 4),
        _loop_denom_f32=torch.ones(2, 1),
    )
    dummy._apply_ortho_or_add = AceMusicFlashARForConditionalGeneration._apply_ortho_or_add.__get__(dummy)
    dummy._clear_loop_state = AceMusicFlashARForConditionalGeneration._clear_loop_state.__get__(dummy)
    dummy._reinject_later_visit = AceMusicFlashARForConditionalGeneration._reinject_later_visit.__get__(dummy)
    AceMusicFlashARForConditionalGeneration._reinject_final_visit(
        dummy,
        None,
        (torch.zeros(2, dtype=torch.long), torch.zeros(2, 4), None),
        {},
    )
    assert dummy._loop_write is None
    assert dummy._loop_anchor_f32 is None
    assert dummy._loop_denom_f32 is None


def test_model_state_concurrent_stage_tracking_and_preemption(monkeypatch) -> None:
    import numpy as np

    import vllm_omni.model_executor.models.ace_music_flash.loop_lm as loop_lm_mod
    import vllm_omni.worker_v2.model_states.omni_mamba_hybrid as omni_mamba_hybrid_mod

    class _StubOmniMambaHybridModelState:
        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            del vllm_config, encoder_cache, device
            self.max_num_reqs = 4
            self.model = model

        def add_request(self, req_index: int, new_req_data) -> None:
            del req_index, new_req_data

        def remove_request(self, req_id: str) -> None:
            del req_id

        def prepare_inputs(self, input_batch, req_states) -> dict:
            del input_batch, req_states
            return {}

        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict:
            del num_reqs, num_tokens
            return {}

    monkeypatch.setattr(omni_mamba_hybrid_mod, "OmniMambaHybridModelState", _StubOmniMambaHybridModelState)
    monkeypatch.setattr(loop_lm_mod, "_MODEL_STATE_CLS", None)

    state_cls = loop_lm_mod._get_ace_model_state_cls()
    model = SimpleNamespace(_ace_slot_is_music=None, _ace_current_step_all_music=False)
    ms = state_cls(None, model, None, torch.device("cpu"))

    def _req(req_id: str, stage: str | None) -> SimpleNamespace:
        extra = {"ace_stage": stage} if stage is not None else {}
        return SimpleNamespace(req_id=req_id, sampling_params=SimpleNamespace(extra_args=extra))

    def _batch(slots: list[int]) -> SimpleNamespace:
        return SimpleNamespace(num_reqs=len(slots), idx_mapping_np=np.array(slots, dtype=np.int32))

    # Step T: pure music request A in slot 0.
    ms.add_request(0, _req("req-a", "music"))
    ms.prepare_inputs(_batch([0]), None)
    assert model._ace_current_step_all_music is True

    # Step T+1: plan request B (window=0) admitted into slot 1, chunked/preempted so step T+1 only runs slot 0.
    ms.add_request(1, _req("req-b", "plan"))
    ms.prepare_inputs(_batch([0]), None)
    assert model._ace_current_step_all_music is True

    # Step T+2: request B enters sampling alongside A -> MUST immediately see False (no text masking!).
    ms.prepare_inputs(_batch([0, 1]), None)
    assert model._ace_current_step_all_music is False
    ms.prepare_inputs(_batch([1]), None)
    assert model._ace_current_step_all_music is False

    # Preemption / completion of B restores pure-music fast path deterministically.
    ms.remove_request("req-b")
    ms.prepare_inputs(_batch([0]), None)
    assert model._ace_current_step_all_music is True
    assert bool(model._ace_slot_is_music[1]) is False

    # Dummy / capture runs always force full-vocab False.
    ms.prepare_dummy_inputs(1, 8)
    assert model._ace_current_step_all_music is False


def test_logits_processors_vocab_limit_and_window_penalty() -> None:
    import numpy as np

    from vllm_omni.model_executor.models.ace_music_flash.constants import (
        PENALTY_EXTRA_ARG,
        STAGE_HISTORY_EXTRA_ARG,
        VOCAB_LIMIT_EXTRA_ARG,
        WINDOW_EXTRA_ARG,
    )
    from vllm_omni.model_executor.models.ace_music_flash.logits_processors import (
        StageWindowPenaltyLogitsProcessor,
        TextVocabLimitLogitsProcessor,
        apply_window_penalty,
    )

    # 1. TextVocabLimitLogitsProcessor uniform fast path & mixed per-request path
    req_states = SimpleNamespace(
        device=torch.device("cpu"),
        max_num_reqs=4,
        prompt_len=SimpleNamespace(np=np.array([4, 4, 0, 0], dtype=np.int64)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((4, 16), dtype=torch.int64)),
    )
    vlp = TextVocabLimitLogitsProcessor(None, req_states)
    assert vlp.add_request(0, SimpleNamespace(extra_args={VOCAB_LIMIT_EXTRA_ARG: 6})) is True
    assert vlp.add_request(1, SimpleNamespace(extra_args={VOCAB_LIMIT_EXTRA_ARG: 0})) is False
    vlp.apply_staged_writes()

    # Uniform positive limit
    logits_u = torch.ones((1, 10))
    ctx_u = SimpleNamespace(idx_mapping_np=np.array([0]), expanded_idx_mapping=torch.tensor([0]))
    out_u = vlp.apply(logits_u.clone(), ctx_u)
    assert torch.isfinite(out_u[0, :6]).all() and torch.isneginf(out_u[0, 6:]).all()

    # Mixed (req 0 capped at 6, req 1 uncapped)
    logits_m = torch.ones((2, 10))
    ctx_m = SimpleNamespace(idx_mapping_np=np.array([0, 1]), expanded_idx_mapping=torch.tensor([0, 1]))
    out_m = vlp.apply(logits_m.clone(), ctx_m)
    assert torch.isneginf(out_m[0, 6:]).all() and torch.isfinite(out_m[1]).all()

    # 2. Frequency-powered window penalty math (positive divided, negative multiplied by penalty**count)
    logits = torch.tensor([[2.0, -3.0, 4.0, 1.0]])
    token_ids = torch.tensor([[0, 0, 1, 2]])
    valid = torch.tensor([[True, True, True, False]])
    penalties = torch.tensor([1.5])
    out = apply_window_penalty(logits.clone(), token_ids, valid, penalties)
    assert math.isclose(float(out[0, 0]), 2.0 / (1.5**2), rel_tol=1e-5)
    assert math.isclose(float(out[0, 1]), -3.0 * 1.5, rel_tol=1e-5)
    assert math.isclose(float(out[0, 2]), 4.0, rel_tol=1e-5)  # invalid position untouched

    # 3. StageWindowPenaltyLogitsProcessor end-to-end with draft tokens
    swp = StageWindowPenaltyLogitsProcessor(None, req_states)
    req_states.all_token_ids.gpu[0, :6] = torch.tensor([1, 2, 3, 4, 5, 5])
    assert swp.add_request(
        0,
        SimpleNamespace(extra_args={WINDOW_EXTRA_ARG: 4, PENALTY_EXTRA_ARG: 2.0, STAGE_HISTORY_EXTRA_ARG: 0}),
    )
    swp.apply_staged_writes()
    ctx_s = SimpleNamespace(
        idx_mapping_np=np.array([0]),
        expanded_idx_mapping=torch.tensor([0, 0]),
        pos=torch.tensor([5, 6]),
        expanded_local_pos=torch.tensor([0, 1]),
        input_ids=torch.tensor([5, 5]),
    )
    out_s = swp.apply(torch.full((2, 10), 4.0), ctx_s)
    # Row 0 (pos=5, start=4): window covers pos 4,5 -> token 5 twice -> 4.0 / 2**2 = 1.0
    assert math.isclose(float(out_s[0, 5]), 1.0, rel_tol=1e-5)
    # Row 1 (pos=6, draft token=5): window covers pos 4,5,6 -> token 5 three times -> 4.0 / 2**3 = 0.5
    assert math.isclose(float(out_s[1, 5]), 0.5, rel_tol=1e-5)


def test_contract_cot_abc_and_condition_formatting() -> None:
    from vllm_omni.model_executor.models.ace_music_flash.contract import (
        build_condition_from_plan,
        build_music_prompt,
        completed_abc_prefix,
        extract_cot,
        format_condition,
        parse_cot_metadata,
    )

    raw = "<think>\nbpm: 120\ncaption: Synthpop\nduration: 185\nkeyscale: C major\ntimesignature: 4\nlanguage: en\n</think>extra"
    cot, closed = extract_cot(raw)
    assert closed is True and cot.endswith("</think>")
    meta = parse_cot_metadata(cot)
    assert meta["bpm"] == 120 and meta["duration"] == 185 and meta["timesignature"] == "4"

    cond, dur = build_condition_from_plan(meta, caption="User", lyrics="[Verse]\nHello world")
    assert dur == 185.0 and cond.caption == "Synthpop" and cond.caption_source == "cot"
    prompt_txt, lyric_txt = format_condition(cond)
    assert "- duration: 185 seconds" in prompt_txt and "# Languages\nen\n" in lyric_txt

    abc_partial = "X:1\nM:4/4\nK:C\nCDEF | GABC | D"
    assert completed_abc_prefix(abc_partial) == "X:1\nM:4/4\nK:C\nCDEF | GABC |"

    mp = build_music_prompt("Cap", "[Instrumental]", cot, use_abc=False)
    assert "use_abc: false" in mp and mp.endswith("</think>\n\n")


def test_dspark_music_tail_math_parity() -> None:
    from vllm_omni.model_executor.models.ace_music_flash.constants import EOS_TOKEN_ID

    torch.manual_seed(42)
    hidden_dim, markov_rank, tail_size, offset = 16, 8, 32, 48
    vocab = offset + tail_size
    num_reqs, n_spec = 2, 3

    hidden = torch.randn(num_reqs * n_spec, hidden_dim, dtype=torch.bfloat16)
    lm_w = torch.randn(vocab + 16, hidden_dim, dtype=torch.bfloat16)
    mw2_w = torch.randn(vocab + 16, markov_rank, dtype=torch.bfloat16)
    markov_emb = torch.randn(num_reqs, markov_rank, dtype=torch.bfloat16)

    full_base = F.linear(hidden, lm_w)[:, :vocab].view(num_reqs, n_spec, vocab)
    tail_base = F.linear(hidden, lm_w[offset:vocab]).view(num_reqs, n_spec, tail_size)
    assert torch.equal(tail_base, full_base[:, :, offset:vocab])

    full_bias = F.linear(markov_emb, mw2_w)[:, :vocab]
    tail_bias = F.linear(markov_emb, mw2_w[offset:vocab])
    assert torch.equal(tail_bias, full_bias[:, offset:vocab])

    full_step0 = full_base[:, 0].clone()
    full_step0[:, :offset] = float("-inf")
    full_combined = full_step0 + full_bias

    cache = torch.full((num_reqs, 1, vocab), float("-inf"), dtype=torch.bfloat16)
    cache[:, 0, offset:vocab] = tail_base[:, 0] + tail_bias
    assert torch.equal(cache[:, 0, offset:vocab], full_combined[:, offset:vocab])
    assert torch.isneginf(cache[:, 0, :offset]).all()
    assert torch.equal(full_combined.argmax(dim=-1), (tail_base[:, 0] + tail_bias).argmax(dim=-1) + offset)
    assert EOS_TOKEN_ID == 248044
