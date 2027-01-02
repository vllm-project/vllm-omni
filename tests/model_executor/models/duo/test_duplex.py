# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joined cross-stage tests for Duo H50 handoff, clean-commit-to-codec, AV wire, and transactional lifecycle."""

from __future__ import annotations

import json
from types import SimpleNamespace as Ns

import numpy as np
import pybase64 as base64
import pytest
import torch

from vllm_omni.clients.duplex import wrap_event
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.diffusion.models.duo.codec import codec_from_wire
from vllm_omni.diffusion.models.duo.contracts import condition_from_wire
from vllm_omni.engine.duplex import realtime_events as rt_ev
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
from vllm_omni.engine.duplex.events import AudioDelta, ResponseDone, Speak
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.helpers import next_commit_allowed
from vllm_omni.model_executor.models.duo import duplex as duplex_mod
from vllm_omni.model_executor.models.duo import frame_v5 as f5
from vllm_omni.model_executor.models.duo import session as sess_mod
from vllm_omni.model_executor.models.duo.intent import H50_KEY, IDS_KEY, POSITIONS_KEY
from vllm_omni.model_executor.models.duo.media import av_chunk_timing, encode_av_chunk, sample_boundary
from vllm_omni.model_executor.stage_input_processors.duo import intent_to_realization, realization_to_codec
from vllm_omni.protocol.realtime.session import RealtimeInputDefaults

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_WF, BP = (False, False, False, (False, None)), sess_mod.BlockPhase


class _Tok:
    _ids = {"<wait>": 151676, "<blank>": 151677, "<chunk_708>": 151679, "<speak>": 151680, "<|im_end|>": 151645}
    all_special_tokens, all_special_ids = list(_ids), list(_ids.values())
    duplex_protocol_manifest = {"training_options": {"explicit_speak_token": True}}

    def __len__(self):
        return 152000

    def encode(self, t, add_special_tokens=False):
        return [100 + i for i, _ in enumerate(t.split())] if t.strip() else []

    def convert_tokens_to_ids(self, tok):
        return self._ids[tok]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"w{i}" for i in ids if i not in (151676, 151680))


def _open(plugin: duplex_mod.DuoDuplexPlugin, epoch: int):
    st = plugin.create_session_state()
    st.request_id = duplex_resource_request_id(DuplexFence("call", epoch), "stage0")
    st.incarnation, st.session_id = plugin._allocate_session_key("call", epoch, st.tenant)
    st.fence, st.phase = epoch, BP.READY
    plugin.data_plane.bind_state(st.request_id, st)
    return st


def _pkt(plugin, st, idx, *, action="wait", text="", final=False, turn_id=None):
    cid = f"{st.request_id}-inc{st.incarnation}-block{idx}"
    st.pending = sess_mod.PendingBlock(idx, None, [], False, 16, {}, None, _WF, turn_id, cid, action, text, final)
    st.phase = BP.CODEC
    plugin.data_plane.bind_state(cid, sess_mod.DuoChunkState(cid, st, idx))
    n = sample_boundary(idx + 1) - sample_boundary(idx)
    rgb = np.stack([np.full((8, 8, 3), k * 10, dtype=np.uint8) for k in range(17)])
    wave = np.stack((np.full(n, 0.25), np.full(n, -0.25)))
    meta = {"session_id": st.session_id, "fence": st.fence, "block": idx}
    return Ns(request_id=cid, stage_id=2, custom_output={"payload": encode_av_chunk(rgb, wave, idx), "metadata": meta})


def test_h50_handoff_explicit_key_rollback_and_segment_release(monkeypatch):
    class _Ser:
        prefix = [1, 2, 3, 4]

        def __init__(self, *a, **kw):
            pass

        def fragment(self, rgb, *, frame_start, user_token_ids=()):
            toks = ([1, 2, 3, 4] if frame_start == 0 else [9]) + [50] + (list(user_token_ids) or [60])
            sh = (1, 2) if frame_start == 0 else None
            return f5.FrameV5Fragment({"prompt_token_ids": list(toks)}, list(toks), sh, (2, 3) if sh else None, (2, 0))

    monkeypatch.setattr(duplex_mod, "NativeFrameV5Serializer", _Ser)
    plugin = duplex_mod.DuoDuplexPlugin(None)
    plugin.tokenizer, plugin.processor, plugin.reference = _Tok(), object(), torch.zeros(24, 1, 24, 20)
    plugin.options, plugin.max_rows, plugin.eos = {"assistant_description": "Host"}, 4096, 151645
    plugin.is_duo_1_2 = plugin.c2_clock_off = True
    st, fence = plugin.create_session_state(), DuplexFence("call", 0)
    rgb: np.ndarray = np.zeros((17, 8, 8, 3), dtype=np.uint8)
    rid = duplex_resource_request_id(fence, "stage0")
    plugin._initialize_epoch(st, rid, fence, {})

    kw = dict(request_id=rid, fence=fence, runtime_config={"max_tokens": 16}, seq=0, turn_seq=0, payload={}, final=True)
    sp = Ns(max_tokens=16, allowed_token_ids=None, extra_args=None)
    sc = {"realization_session_state": st, "conversation": [{"role": "user", "content": "Hi?"}]}
    plugin.plan_append(**kw, session_config=sc, sampling_params=sp, prepared_rgb=rgb)
    assert st.phase == BP.PREPARING and not st.consumed_user_texts
    plugin.rollback_append_plan(rid)
    assert st.phase == BP.READY and st.pending is None and st.last_frames is None

    sp0 = Ns(max_tokens=16, allowed_token_ids=None, extra_args=None)
    plugin.plan_append(**kw, session_config={"realization_session_state": st}, sampling_params=sp0, prepared_rgb=rgb)
    plugin.commit_append_plan(rid)
    assert st.phase == BP.INTENT and sp0.extra_args["intent_first_user"] == 4
    assert st.pending is not None
    exp0 = list(st.pending.expected_token_ids)
    n0 = len(exp0)
    h0 = torch.arange(n0 * 5120, dtype=torch.float32).reshape(n0, 5120)
    mm0 = {
        H50_KEY: h0,
        IDS_KEY: torch.tensor(exp0, dtype=torch.long),
        POSITIONS_KEY: torch.arange(n0 * 3).reshape(n0, 3),
    }
    out0 = Ns(request_id=rid, finished=True, outputs=[Ns(token_ids=[151645])], custom_output=mm0)
    fwd0 = plugin.plan_partial_stage_output(None, 0, 0, out0, None)
    assert fwd0.model_state_session_key == st.session_id and st.phase == BP.REALIZATION and st.connector._seg is None
    cond0 = condition_from_wire(intent_to_realization([fwd0.output])["additional_information"]["duo_condition"])
    assert cond0.session_id == st.session_id and cond0.block == 0 and cond0.prefix is not None


def test_clean_commit_to_codec_and_duplicate_suppression():
    from vllm.sampling_params import SamplingParams

    plugin = duplex_mod.DuoDuplexPlugin(None)
    plugin.eos, plugin.tokenizer = 151645, _Tok()

    def _mk(n):
        return Ns(num_inference_steps=n, extra_args=None, clone=lambda: Ns(num_inference_steps=n, extra_args=None))

    defs = (SamplingParams(temperature=0.7, max_tokens=16), _mk(4), _mk(1))
    assert (
        plugin.configure_sampling_params(runtime_config={"max_tokens": 64}, defaults=defs)[1].num_inference_steps == 50
    )
    for bad in ({"sampling_stage": "dmd"}, {"realization_num_inference_steps": 50, "sampling_steps": 4}):
        plugin.options = bad
        with pytest.raises(DuplexRuntimeConfigError):
            plugin.configure_sampling_params(runtime_config={"max_tokens": 64}, defaults=defs)
    plugin.options = {}

    st = _open(plugin, 0)
    st.reference = torch.zeros(24, 1, 2, 2)
    cid = f"{st.request_id}-inc{st.incarnation}-block0"
    st.pending = sess_mod.PendingBlock(0, None, [], False, 16, {}, None, _WF, 7, cid, "speak", "hi", True)
    st.phase = BP.REALIZATION
    plugin.data_plane.bind_state(cid, sess_mod.DuoChunkState(cid, st, 0))
    meta = {"session_id": st.session_id, "fence": 0, "block": 0, "phase": "clean_committed", "clean_committed": True}
    meta |= {"commit_nfe": 1, "sampling_stage": "causal", "denoise_nfe": 50, "flow_shift": 1.0}
    pay = {"video_latent": torch.zeros(1, 5, 96), "audio_latent": torch.zeros(1, 58, 32)}
    real_out = Ns(request_id=cid, custom_output={"metadata": meta, "payload": pay})
    plan = plugin.plan_partial_stage_output(None, 1, 0, real_out, None)
    assert plan.forward and plan.model_state_session_key == st.session_id and st.phase == BP.CODEC
    assert not plugin.plan_partial_stage_output(None, 1, 0, real_out, None).forward
    blk = codec_from_wire(realization_to_codec([plan.output])["additional_information"]["duo_codec"])
    assert blk.session_id == st.session_id and blk.block == 0 and blk.final is True

    co = plan.output.custom_output
    muts: list[tuple[str, str, object]] = [("metadata", "commit_nfe", True), ("metadata", "denoise_nfe", 4)]
    muts += [("realization_codec_route", "height", None), ("payload", "video_latent", None)]
    for k, fld, v in muts:
        cand = Ns(
            request_id=cid, custom_output={s: dict(co[s]) for s in ("metadata", "payload", "realization_codec_route")}
        )
        cand.custom_output[k].pop(fld) if v is None else cand.custom_output[k].__setitem__(fld, v)
        with pytest.raises(ValueError):
            realization_to_codec([cand])


def test_av_wire_wait_speak_and_non_duo_isolation():
    assert StageConfigFactory.try_infer_model_type("Duotone", trust_remote_code=False) is None
    plugin = duplex_mod.DuoDuplexPlugin(None)
    st = _open(plugin, 0)
    proj = rt_ev.RealtimeProjectionState("call", "duo", defaults=RealtimeInputDefaults(output_sample_rate_hz=24000))
    rt_ev.project_internal_event(proj, {"type": "response.created", "response_id": "r1"})
    elapsed, counts = 0, []
    for idx in range(3):
        act, txt = ("speak", "hello") if idx == 1 else ("wait", "")
        out = _pkt(plugin, st, idx, action=act, text=txt, final=idx == 2, turn_id=10 + idx)
        ctx = DuplexDataPlaneContext(epoch=0, active_response_id="r1")
        (res,) = plugin.data_plane.project({"data_plane_outputs": [out]}, context=ctx)
        elapsed += res["audio_duration_ms"]
        counts.append(sample_boundary(idx + 1) - sample_boundary(idx))
        assert res["model_speak"] is (idx == 1) and res["model_turn_id"] == 10 + idx
        ev_in = {**res, "type": "response.output_audio.delta", "response_id": "r1", "audio": res["audio_data"]}
        ev_in |= {"format": "pcm16", "audio_duration_ms": elapsed}
        evs = rt_ev.project_internal_event(proj, ev_in)
        assert any(isinstance(e, Speak) for e in evs) == (idx == 1)
        wire = next(e.to_realtime() for e in evs if isinstance(e, AudioDelta))
        assert wire["sample_rate_hz"] == 32000 and wire["channels"] == 2
        assert {k: wire["video"][k] for k in av_chunk_timing(idx)} == av_chunk_timing(idx)
        assert wrap_event(wire).audio == base64.b64decode(res["audio_data"])
        if idx == 2:
            meta = next(e.to_realtime() for e in evs if isinstance(e, ResponseDone))["response"]["metadata"]
            assert "audio" not in meta and "video" not in meta
        plugin.data_plane.close_stream(out.request_id)
    assert counts == [22667, 22667, 22666] and sum(counts) == 68000 and st.phase == BP.FINISHED

    # Other models can use the shared synchronized AV path with their own audio format/rate/channels.
    rt_ev.project_internal_event(proj, {"type": "response.created", "response_id": "r_other"})
    pcm = base64.b64encode(np.zeros(3200, dtype="<i2").tobytes()).decode("ascii")
    other_av = {
        "type": "response.output_audio.delta",
        "response_id": "r_other",
        "audio": pcm,
        "format": "pcm16",
        "sample_rate_hz": 48000,
        "channels": 1,
        "synchronized_av": True,
        "video": {"chunk_index": 0, "codec": "jpeg", "frames": ["a"]},
        "end_of_turn": True,
    }
    other_evs = rt_ev.project_internal_event(proj, other_av)
    other_wire = next(e.to_realtime() for e in other_evs if isinstance(e, AudioDelta))
    assert other_wire["format"] == "pcm16" and other_wire["sample_rate_hz"] == 48000 and other_wire["channels"] == 1
    assert other_wire["video"] == {"chunk_index": 0, "codec": "jpeg", "frames": ["a"]}
    assert (
        "video" not in next(e.to_realtime() for e in other_evs if isinstance(e, ResponseDone))["response"]["metadata"]
    )

    rt_ev.project_internal_event(proj, {"type": "response.created", "response_id": "r2"})
    non_duo = {"type": "response.output_audio.delta", "response_id": "r2", "audio": pcm, "format": "pcm16"}
    non_duo |= {"sample_rate_hz": 32000, "video": {}, "end_of_turn": True}
    evs = rt_ev.project_internal_event(proj, non_duo)
    assert next(e.to_realtime() for e in evs if isinstance(e, AudioDelta))["sample_rate_hz"] == 24000
    assert "video" in next(e.to_realtime() for e in evs if isinstance(e, ResponseDone))["response"]["metadata"]


@pytest.mark.asyncio
async def test_p0_p1_regressions_and_atomic_startup(tmp_path, monkeypatch):
    from transformers import AutoProcessor, AutoTokenizer

    plugin = duplex_mod.DuoDuplexPlugin(None)
    st = _open(plugin, 0)
    st.connector = sess_mod.H50Connector(st.request_id, 0)
    r1 = st.audio_buffer.prepare_append(
        {"video_frames": ["aaa", "bb"]}, operation_id="op1", chunk_period_ms=708, allow_emit=False
    )
    assert st.audio_buffer.pending_byte_count == 5
    r1.rollback()
    assert st.audio_buffer.pending_byte_count == 0
    late = _pkt(plugin, st, 0)
    plugin.data_plane.close_stream(st.request_id)
    assert st.connector.closed
    assert not list(plugin.data_plane.project({"data_plane_outputs": [late]}, context=DuplexDataPlaneContext(epoch=1)))
    sess = Ns(active_response_id="r1", capabilities=plugin.capabilities(max_sessions=1))
    rels = [
        plugin.release_concurrent_turn_requests(stage_id=s, segment_finished=True, output=None, context=None)
        for s in (0, 1, 2)
    ]
    assert [next_commit_allowed(sess, None, concurrent_turn_requests_released=r) for r in rels] == [False] * 3
    assert plugin.defers_unreleased_video_commits is True
    assert plugin.plan_partial_stage_output(None, 0, 0, Ns(request_id="non-duo-req"), None) is None

    st_b = _open(plugin, 0)
    st_b.phase = BP.CODEC
    st_b.pending = sess_mod.PendingBlock(0, None, [], False, 16, {}, None, _WF, 7, "child-b", "speak")
    plugin.data_plane.bind_state("child-b", sess_mod.DuoChunkState("child-b", st_b, 0))
    vid_ok = {**av_chunk_timing(0), "codec": "jpeg", "frames": ["a"] * 17}
    bp = {"audio_data": "AA==", "audio_format": "pcm16", "sample_rate_hz": 32000, "channels": 2, "video": vid_ok}
    bads = [
        {**bp, "audio_data": ""},
        {**bp, "audio_format": "wav"},
        {**bp, "sample_rate_hz": 24000},
        {**bp, "channels": 1},
        {**bp, "video": {**vid_ok, "frames": [None] * 17}},
        {**bp, "video": {**vid_ok, "video_time_base": [1, 30]}},
        {**bp, "video": {**vid_ok, "frame_pts": [False] + list(range(1, 17))}},
        {**bp, "model_speak": False},
        {**bp, "video": {"chunk_index": 0, "frames": ["a"] * 17}},
    ]
    for bad_pkt in bads:
        meta = {"session_id": st_b.session_id, "fence": 0, "block": 0}
        bad_out = Ns(stage_id=2, request_id="child-b", custom_output={"metadata": meta, "payload": bad_pkt})
        with pytest.raises(ValueError, match="Malformed Duo codec AV payload"):
            list(plugin.data_plane.project({"data_plane_outputs": [bad_out]}, context=DuplexDataPlaneContext(epoch=0)))
        assert st_b.next_block == 0 and st_b.phase == BP.CODEC and st_b.pending is not None

    f9, sc_b = Ns(session_id="s", epoch=0, turn_id=9), {"realization_session_state": st_b}
    with pytest.raises(DuplexRuntimeConfigError, match="Epoch unavailable"):
        await plugin.prepare_append_plan(
            request_id=st_b.request_id, fence=f9, session_config=sc_b, runtime_config={}, payload={"video_frames": []}
        )

    rs = rt_ev.RealtimeProjectionState(session_id="s")
    rd_bad = {"response_id": "r1", "synchronized_av": True, "video": {}}
    rd_bad_fmt = {
        "response_id": "r1",
        "synchronized_av": True,
        "format": "bogus",
        "sample_rate_hz": 24000,
        "channels": 1,
        "video": {"chunk_index": 0, "codec": "jpeg", "frames": ["a"]},
    }
    rd_ok = {"response_id": "r1", "synchronized_av": True, "format": "pcm16", "sample_rate_hz": 24000, "channels": 1}
    rd_ok["video"] = {"chunk_index": 0, "codec": "jpeg", "frames": ["a"]}
    assert "video" in rt_ev._realtime_response_done_event(rs, rd_bad).response["metadata"]
    assert "video" in rt_ev._realtime_response_done_event(rs, rd_bad_fmt).response["metadata"]
    assert "video" not in rt_ev._realtime_response_done_event(rs, rd_ok).response["metadata"]

    ad_dir, ref_path, cfg_path = tmp_path / "ad", tmp_path / "ref.pt", tmp_path / "session.json"
    ad_dir.mkdir()
    (ad_dir / "adapter_model.safetensors").write_bytes(b"ok")
    torch.save(torch.zeros(1), ref_path)
    cfg = {"processor": "p", "tokenizer": "t", "intent_protocol_manifest": "m", "reference_latent": str(ref_path)}
    cfg_path.write_text(json.dumps(cfg))
    monkeypatch.setenv("VLLM_OMNI_DUO_SESSION_CONFIG", str(cfg_path))
    tok = _Tok()
    setattr(tok, "duplex_intent_profile", "1.0")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda p: tok)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda p: object())
    monkeypatch.setattr(duplex_mod, "bind_intent_protocol", lambda *a, **kw: None)
    monkeypatch.setattr(duplex_mod, "sha256_file", lambda p: duplex_mod.DUO_1_0_INTENT_ADAPTER_SHA256)
    p2 = duplex_mod.DuoDuplexPlugin(None)
    hf = Ns(
        intent_adapter_path=str(ad_dir), duo_forbidden_token_ids=f5.forbidden_token_ids(tok), intent_c2_clock_off=None
    )
    mc = Ns(max_model_len=8192, hf_config=hf)
    with pytest.raises(DuplexRuntimeConfigError):
        await p2.prepare_runtime_config(DuplexSessionConfig(response_format="pcm16"), model_config=mc)
    assert p2.processor is p2.tokenizer is p2.reference is None
    torch.save(torch.zeros(24, 1, 24, 20), ref_path)
    await p2.prepare_runtime_config(DuplexSessionConfig(response_format="pcm16"), model_config=mc)
    assert p2.processor is not None and p2.max_rows == 8192 and p2.eos == 151645
