# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Session B cross-toxic-review hardening fixes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_stage0_ref_audio_cache_honors_explicit_false_and_bundled_only_default(monkeypatch) -> None:
    """Verify real-constructor ref-audio cache policy: explicit false, single-entry custom, and LoRA bypass."""
    import base64
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
        MiniCPMO45Stage0DuplexRuntime,
        _MiniCPMO45Stage0SessionState,
    )
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import OPTIONS_KEY
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    pcm_a = np.linspace(-0.2, 0.2, 320, dtype=np.float32)
    pcm_b = np.linspace(0.2, -0.2, 320, dtype=np.float32)
    b64_a = base64.b64encode(pcm_a.tobytes()).decode("ascii")
    b64_b = base64.b64encode(pcm_b.tobytes()).decode("ascii")

    def _run_sequence(
        clips: list[str],
        *,
        cfg_cache_ref: bool | None,
        bundled: bool,
        lora_config: object | None = None,
        cfg_cache_default: bool | None = None,
        clear_after_first: bool = False,
    ) -> tuple[int, int, int, MiniCPMO55Stage0DuplexRuntime]:
        cfg_kwargs: dict[str, object] = {}
        if cfg_cache_ref is not None:
            cfg_kwargs["duplex_cache_ref_audio"] = cfg_cache_ref
        if cfg_cache_default is not None:
            cfg_kwargs["duplex_cache_default_reference"] = cfg_cache_default
        stage_model = SimpleNamespace(
            config=SimpleNamespace(**cfg_kwargs),
            vllm_config=SimpleNamespace(lora_config=lora_config),
            processor=SimpleNamespace(process_audio=lambda *a, **k: {}, tokenizer=None),
            get_audio_embedding=lambda *a, **k: torch.ones((2, 4)),
            parameters=lambda: iter([torch.zeros(1)]),
        )
        rt = MiniCPMO55Stage0DuplexRuntime(stage_model, model_path="", device="cpu")
        rt.unit_token_id = 1
        rt.audio_start_token_id = 2
        rt.audio_end_token_id = 3

        encode_calls = 0
        decode_calls = 0
        embed_calls = 0
        orig_decode = rt._decode_ref_audio_from_session_config

        def _fake_base_encode(self, ref_audio, *, state=None):
            nonlocal encode_calls
            encode_calls += 1
            return torch.ones((2, 4))

        def _counted_decode(session_cfg):
            nonlocal decode_calls
            decode_calls += 1
            return orig_decode(session_cfg)

        def _counted_embed(ids):
            nonlocal embed_calls
            embed_calls += 1
            return [torch.zeros((1, 4)) for _ in ids]

        monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_stage_ref_audio_embeddings", _fake_base_encode)
        monkeypatch.setattr(rt, "_decode_ref_audio_from_session_config", _counted_decode)
        monkeypatch.setattr(rt, "_stage_runtime_ready", lambda: True)
        monkeypatch.setattr(rt, "_require_special_token_ids", lambda: None)
        monkeypatch.setattr(rt, "_token_embedding_signature", lambda: ("sig",))
        monkeypatch.setattr(rt, "_encode_text_cached", lambda text: [10] if text else [])
        monkeypatch.setattr(rt, "_embed_tokens_batch", _counted_embed)
        monkeypatch.setattr(rt, "_vision_embedding_placeholder_token_id", lambda: 9)
        monkeypatch.setattr(rt, "_required_token_id", lambda name: 1)

        for idx, clip in enumerate(clips):
            state = _MiniCPMO45Stage0SessionState(session_id=f"s{idx}")
            rt._prepare_session_context(
                state,
                {},
                runtime_config={
                    "ref_audio_data": clip,
                    "ref_audio_format": "pcm_f32le",
                    "duplex_default_reference": bundled,
                    OPTIONS_KEY: {"slot_protocol": False},
                },
            )
            if clear_after_first and idx == 0:
                rt.clear_weight_caches()
        return encode_calls, decode_calls, embed_calls, rt

    # Explicit false disables all reference caching (bundled and custom).
    assert _run_sequence([b64_a, b64_a], cfg_cache_ref=False, bundled=True)[0] == 2
    assert _run_sequence([b64_a, b64_a], cfg_cache_ref=False, bundled=False)[0] == 2
    # Omitted default caches bundled references only.
    assert _run_sequence([b64_a, b64_a], cfg_cache_ref=None, bundled=False)[0] == 2
    assert _run_sequence([b64_a, b64_a], cfg_cache_ref=None, bundled=True)[0] == 1
    # Custom clips with duplex_cache_ref_audio=True use strict single-entry raw+context caching
    # (A->A reuses packed context without re-decoding or re-embedding; A->B->A evicts A)
    # and never populate the inherited 64-entry caches.
    calls_aa, dec_aa, emb_aa, rt_aa = _run_sequence([b64_a, b64_a], cfg_cache_ref=True, bundled=False)
    assert calls_aa == 1
    assert dec_aa == 1
    assert emb_aa == 2
    assert not getattr(rt_aa, "_ref_raw_embed_cache", None)
    assert not getattr(rt_aa, "_reference_embed_cache", None)
    assert not getattr(rt_aa, "_session_context_cache", None)
    assert getattr(rt_aa, "_last_custom_ref_raw", None) is not None
    assert getattr(rt_aa, "_last_custom_session_context", None) is not None
    calls_aba, dec_aba, _, rt_aba = _run_sequence([b64_a, b64_b, b64_a], cfg_cache_ref=True, bundled=False)
    assert calls_aba == 3
    assert dec_aba == 3
    assert not getattr(rt_aba, "_ref_raw_embed_cache", None)
    assert not getattr(rt_aba, "_session_context_cache", None)
    # clear_weight_caches evicts the single-entry custom raw+context caches too.
    calls_clr, dec_clr, _, _ = _run_sequence([b64_a, b64_a], cfg_cache_ref=True, bundled=False, clear_after_first=True)
    assert calls_clr == 2
    assert dec_clr == 2
    # Active LoRA disables bundled and custom ref caching even when YAML overrides enable both.
    calls_lora, _, _, rt_lora = _run_sequence(
        [b64_a, b64_a], cfg_cache_ref=True, cfg_cache_default=True, bundled=True, lora_config=object()
    )
    assert calls_lora == 2
    assert rt_lora._reference_is_stateless() is False
    assert not getattr(rt_lora, "_session_context_cache", None)
    assert getattr(rt_lora, "_last_custom_ref_raw", None) is None
    assert getattr(rt_lora, "_last_custom_session_context", None) is None

    # Switching from ordinary session A to tool sessions B/C must not retain A's raw string.
    assert not hasattr(rt_aa, "_last_ref_raw_key")
    rt_tool = _run_sequence([b64_a, b64_a], cfg_cache_ref=True, bundled=False)[3]
    for clip in (np.full(1600, 0.5, dtype=np.float32), np.full(1600, 0.75, dtype=np.float32)):
        st = _MiniCPMO45Stage0SessionState(session_id="tool")
        rt_tool._stage_ref_audio_embeddings(clip, state=st)
    assert getattr(rt_tool, "_last_custom_ref_raw", None) is None
    assert getattr(rt_tool, "_last_custom_session_context", None) is None
    assert not hasattr(rt_tool, "_last_ref_raw_key")

    # Bundled context cache stays bounded by total retained bytes across distinct prompts.
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex import stage0 as stage0_mod

    rt_cap = _run_sequence([b64_a], cfg_cache_ref=True, cfg_cache_default=True, bundled=True)[3]
    orig_max = stage0_mod._SESSION_CONTEXT_CACHE_MAX_BYTES
    orig_entry = stage0_mod._SESSION_CONTEXT_CACHE_MAX_ENTRY_BYTES
    try:
        stage0_mod._SESSION_CONTEXT_CACHE_MAX_BYTES = 128
        stage0_mod._SESSION_CONTEXT_CACHE_MAX_ENTRY_BYTES = 128
        for i in range(6):
            st = _MiniCPMO45Stage0SessionState(session_id=f"p-{i}")
            rt_cap._prepare_session_context(
                st,
                {"instructions": f"prompt-{i}"},
                runtime_config={
                    "instructions": f"prompt-{i}",
                    "duplex_default_reference": True,
                    "ref_audio_data": b64_a,
                    "ref_audio_format": "pcm_f32le",
                    OPTIONS_KEY: {"slot_protocol": False},
                },
            )
        total_bytes = sum(
            c.embeddings.numel() * c.embeddings.element_size() for c in rt_cap._session_context_cache.values()
        )
        assert total_bytes <= 128
        assert rt_cap._session_context_cache_bytes == total_bytes
    finally:
        stage0_mod._SESSION_CONTEXT_CACHE_MAX_BYTES = orig_max
        stage0_mod._SESSION_CONTEXT_CACHE_MAX_ENTRY_BYTES = orig_entry

    # Cold bundled reference shares one immutable tensor across PCM, raw-key, and 5.5 last-ref caches,
    # while session copies remain writable/isolated and clear_reference_cache evicts all three.
    rt_shared = _run_sequence([b64_a], cfg_cache_ref=True, cfg_cache_default=True, bundled=True)[3]
    pcm_t = next(iter(rt_shared._reference_embed_cache.values()))
    raw_t = next(iter(rt_shared._ref_raw_embed_cache.values()))
    assert rt_shared._last_ref is not None
    assert pcm_t is raw_t and pcm_t is rt_shared._last_ref[1]
    st_mut = _MiniCPMO45Stage0SessionState(session_id="mut")
    rt_shared._prepare_session_context(
        st_mut,
        {"instructions": "mut"},
        runtime_config={
            "instructions": "mut",
            "duplex_default_reference": True,
            "ref_audio_data": b64_a,
            "ref_audio_format": "pcm_f32le",
            OPTIONS_KEY: {"slot_protocol": False},
        },
    )
    orig_val = pcm_t.clone()
    for emb in st_mut.context_embeds:
        emb.zero_()
    assert torch.equal(pcm_t, orig_val)
    rt_shared.clear_reference_cache()
    assert rt_shared._reference_embed_cache == {}
    assert rt_shared._ref_raw_embed_cache == {}
    assert rt_shared._last_ref is None


def test_recv_poll_timeout_respects_connector_get_sleep_s() -> None:
    """Connector config connector_get_sleep_s opts into shorter local polling without changing default."""
    from types import SimpleNamespace

    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport_mod

    mixin = object.__new__(transport_mod._OmniConnectorPayloadTransportMixin)
    mixin._omni_connector = SimpleNamespace(config={})
    assert mixin._recv_poll_timeout_s() == transport_mod._RECV_POLL_S == 0.005
    mixin._omni_connector = SimpleNamespace(config={"connector_get_sleep_s": 0.001})
    assert mixin._recv_poll_timeout_s() == 0.001
    mixin._omni_connector = SimpleNamespace(config={"connector_get_sleep_s": 0.5})
    assert mixin._recv_poll_timeout_s() == transport_mod._RECV_POLL_S


def test_streaming_audio_encoder_imports_without_minicpmv4_6(monkeypatch) -> None:
    """Audio-only imports must not depend on MiniCPM-V 4.6 / 5.5 vision modules."""
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.minicpmv4_6", None)
    monkeypatch.delitem(
        sys.modules, "vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder", raising=False
    )
    mod = importlib.import_module("vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder")
    assert hasattr(mod, "StreamingAudioGraphEncoder")


def test_minicpmo55_plugin_split_committed_audio_accepts_raw_bytes_and_base64() -> None:
    """Tool-calling audio split must accept both raw pcm_f32le bytes and base64 payloads."""
    import base64

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.plugin import MiniCPMO55DuplexPlugin
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tools import TOOLS

    plugin = MiniCPMO55DuplexPlugin(lambda *a, **k: None)
    assert plugin.prefers_stage0_unit_pacing is True
    raw = (np.ones(16000 + 8000, dtype=np.float32) * 0.25).tobytes()
    runtime_cfg: dict[str, object] = {TOOLS: [{"name": "ping"}]}

    units_raw, tail_raw = plugin.split_committed_audio({"format": "pcm_f32le", "audio": raw}, runtime_cfg)
    assert len(units_raw) == 1
    assert isinstance(units_raw[0]["audio"], bytes) and len(units_raw[0]["audio"]) == 16000 * 4
    assert isinstance(tail_raw["audio"], bytes) and len(tail_raw["audio"]) == 16000 * 4

    b64 = base64.b64encode(raw).decode("ascii")
    units_b64, tail_b64 = plugin.split_committed_audio({"format": "pcm_f32le", "audio": b64}, runtime_cfg)
    assert len(units_b64) == 1
    assert isinstance(units_b64[0]["audio"], str) and base64.b64decode(units_b64[0]["audio"]) == units_raw[0]["audio"]
    assert isinstance(tail_b64["audio"], str) and base64.b64decode(tail_b64["audio"]) == tail_raw["audio"]


def test_talker_precapture_skips_low_gpu_memory_utilization() -> None:
    """Low Stage-1 gpu_memory_utilization (e.g. colocated single-GPU 4.5 CI) skips startup precapture."""
    from types import SimpleNamespace

    from vllm_omni.worker.talker_cuda_graph import precapture_talker_kstep_graphs

    owner = SimpleNamespace(
        _enforce_eager=False,
        config=SimpleNamespace(duplex_talker_nonterminal_graph=True),
        prepare_cuda_kstep=lambda *a, **k: None,
    )
    runner = SimpleNamespace(
        _kstep_frames=25,
        device=torch.device("cuda", 0),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            cache_config=SimpleNamespace(gpu_memory_utilization=0.15),
        ),
        kv_caches=[object()],
        _talker_cuda_narrow_cache=None,
        pcp_manager=None,
        model=owner,
    )
    assert precapture_talker_kstep_graphs(runner) == 0


def test_stage0_pacing_queue_enforces_backpressure_fifo_and_abort_cleanup() -> None:
    """Unsent Stage-0 updates must stay byte-bounded, deliver FIFO on drain, and release bytes on abort."""
    import asyncio
    from types import SimpleNamespace

    from vllm_omni.engine.duplex.contracts import DuplexStageSubmission
    from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession, InputBufferState
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator, DuplexOrchestratorRequestState

    async def _run() -> None:
        orch = object.__new__(DuplexOrchestrator)
        orch._stage0_max_inflight_units = 2
        orch._stage0_inflight_units = {}
        orch._stage0_bound_replicas = {}
        orch._stage0_pending_updates = {}
        orch._stage0_pending_bytes = {}
        orch._stage0_pump_tasks = {}
        orch._window_replicas = {}
        orch.async_chunk = False
        orch._stage_input_submission = lambda _sid: SimpleNamespace(
            __aenter__=lambda: asyncio.sleep(0),
            __aexit__=lambda *_a: asyncio.sleep(0),
        )
        orch._session_route = lambda _sid, _st: 0

        submitted: list[bytes] = []

        class _FakePool:
            stage_vllm_config = SimpleNamespace(model_config=SimpleNamespace(scheduler_window_policy=None))

            def bind_request_to_replica(self, _rid, _rep) -> None:
                pass

            async def submit_initial(self, _rid, _st, req, **_kw) -> int:
                submitted.append(req.model_intermediate_buffer["audio"])
                return 0

            async def submit_update(self, _rid, _st, req, **_kw) -> int:
                submitted.append(req.model_intermediate_buffer["audio"])
                return 0

        orch.stage_pools = {0: _FakePool()}
        session = object.__new__(DuplexEngineSession)
        session._input = InputBufferState()
        # Allow exactly 256 bytes of queued unsent Stage-0 updates (2 x 100B fits, 3rd triggers backpressure).
        orch.session_manager = SimpleNamespace(
            runtime_config=SimpleNamespace(max_pending_input_bytes_per_session=256),
            runner_for_request_id=lambda rid: SimpleNamespace(session=session) if rid == "req-bp" else None,
        )
        req_state = DuplexOrchestratorRequestState(request_id="req-bp", session_id="sess-bp", session_owned=True)
        orch.request_states = {"req-bp": req_state}

        async def _build_req(rid, _sid, prompt_dict, _sp, **_kw):
            return SimpleNamespace(
                request_id=rid,
                external_req_id=rid,
                model_intermediate_buffer=prompt_dict["model_intermediate_buffer"],
                prompt_token_ids=[1],
                prompt_embeds=None,
                mm_features=None,
            )

        orch._build_next_stage_request = _build_req
        orch._record_stage_admission = lambda _st, ctx, rep: SimpleNamespace(request_id=ctx.request_id, replica_id=rep)

        def _make_sub(tag: bytes, *, already_submitted: bool) -> DuplexStageSubmission:
            return DuplexStageSubmission(
                context=SimpleNamespace(
                    session_id="sess-bp",
                    request_id="req-bp",
                    stage_id=0,
                    stage_sampling_params=SimpleNamespace(),
                ),
                prompt={"model_intermediate_buffer": {"audio": tag * 100}},
                resumable=True,
                already_submitted=already_submitted,
            )

        # Unit 0 goes straight in-flight (inflight=1).
        await orch.submit(_make_sub(b"0", already_submitted=False))
        assert submitted == [b"0" * 100]
        # Unit 1 pumps immediately (inflight=2); units 2 and 3 fill the 256B pending queue (200B charged).
        await orch.submit(_make_sub(b"1", already_submitted=True))
        await asyncio.sleep(0)
        assert submitted == [b"0" * 100, b"1" * 100]
        await orch.submit(_make_sub(b"2", already_submitted=True))
        await orch.submit(_make_sub(b"3", already_submitted=True))
        assert orch._stage0_pending_bytes["req-bp"] == 200
        assert session.pending_input_bytes == 200

        # Unit 4 would push queued bytes to 300 > 256 -> backpressure!
        with pytest.raises(DuplexInputCapacityError) as exc_info:
            await orch.submit(_make_sub(b"4", already_submitted=True))
        assert exc_info.value.code == "input_backpressure"
        assert orch._stage0_pending_bytes["req-bp"] == 200
        assert session.pending_input_bytes == 200

        # Complete one Stage-0 segment -> unit 2 drains FIFO, freeing 100B so unit 4 is admitted.
        orch._on_stage0_segment_finished("req-bp")
        await asyncio.sleep(0)
        assert submitted == [b"0" * 100, b"1" * 100, b"2" * 100]
        assert orch._stage0_pending_bytes["req-bp"] == 100
        assert session.pending_input_bytes == 100
        await orch.submit(_make_sub(b"4", already_submitted=True))
        assert orch._stage0_pending_bytes["req-bp"] == 200
        assert session.pending_input_bytes == 200

        # Abort releases all remaining queued updates and resets byte charges to zero.
        await orch._stop_stage0_pumps(["req-bp"])
        assert "req-bp" not in orch._stage0_pending_updates
        assert "req-bp" not in orch._stage0_pending_bytes
        assert session.pending_input_bytes == 0

    asyncio.run(_run())


def test_custom_voice_handoff_does_not_retain_clips_in_process_caches() -> None:
    """Custom voice clips (>1 KiB) must not linger in process-wide pack/unpack caches after close."""
    import base64
    from types import SimpleNamespace

    from vllm_omni.model_executor.stage_input_processors import minicpmo_4_5_omni as sip

    clip_a = np.linspace(-0.5, 0.5, 600, dtype=np.float32)  # 2,400 bytes (> 1 KiB)
    clip_b = np.linspace(0.5, -0.5, 600, dtype=np.float32)
    b64_a = base64.b64encode(clip_a.tobytes()).decode("ascii")
    b64_b = base64.b64encode(clip_b.tobytes()).decode("ascii")

    with sip._NATIVE_REF_AUDIO_PACK_CACHE_LOCK:
        sip._NATIVE_REF_AUDIO_PACK_CACHE.clear()
    with sip._REF_AUDIO_UNPACK_CACHE_LOCK:
        sip._REF_AUDIO_UNPACK_CACHE.clear()

    try:
        for idx, b64_clip in enumerate((b64_a, b64_b)):
            meta_state: dict[str, object] = {
                "runtime_config": {
                    "ref_audio_data": b64_clip,
                    "ref_audio_format": "pcm_f32le",
                    "ref_audio_sample_rate_hz": 16000,
                }
            }
            packed_res = sip._pack_native_runtime_ref_audio(meta_state)
            assert packed_res is not None
            packed_bytes, packed_sr, is_bundled = packed_res
            assert is_bundled is False and packed_sr == 16000
            assert len(packed_bytes) > 1024
            # Second unit in the same live session reuses session-scoped cache only.
            packed_res2 = sip._pack_native_runtime_ref_audio(meta_state)
            assert packed_res2 is not None and packed_res2[0] is packed_bytes

            tm = SimpleNamespace(request_payload={})
            req = SimpleNamespace(
                external_req_id=f"custom-{idx}",
                request_id=f"custom-{idx}",
                model_intermediate_buffer={
                    "codes": {"ref": packed_bytes},
                    "meta": {"ref_audio_sr": packed_sr},
                },
            )
            payload = sip.tts2code2wav_async_chunk(
                tm,
                {"audio_codes": torch.tensor([1, 2, 3], dtype=torch.long), "finished": True},
                req,
                is_finished=True,
            )
            assert payload is not None
            assert payload.codes.ref is not None and payload.codes.ref.numel() == 600
            del meta_state

        with sip._NATIVE_REF_AUDIO_PACK_CACHE_LOCK:
            assert len(sip._NATIVE_REF_AUDIO_PACK_CACHE) == 0
        with sip._REF_AUDIO_UNPACK_CACHE_LOCK:
            assert len(sip._REF_AUDIO_UNPACK_CACHE) == 0

        # Bundled default references still reuse both process-wide caches.
        bundled_meta: dict[str, object] = {
            "runtime_config": {
                "duplex_default_reference": True,
                "ref_audio_data": b64_a,
                "ref_audio_format": "pcm_f32le",
                "ref_audio_sample_rate_hz": 16000,
            }
        }
        b_packed = sip._pack_native_runtime_ref_audio(bundled_meta)
        assert b_packed is not None and b_packed[2] is True
        tm_b = SimpleNamespace(request_payload={})
        req_b = SimpleNamespace(
            external_req_id="bundled-0",
            request_id="bundled-0",
            model_intermediate_buffer={
                "codes": {"ref": b_packed[0]},
                "meta": {"ref_audio_sr": b_packed[1], "duplex_default_reference": True},
            },
        )
        payload_b = sip.tts2code2wav_async_chunk(
            tm_b,
            {"audio_codes": torch.tensor([1, 2, 3], dtype=torch.long), "finished": True},
            req_b,
            is_finished=True,
        )
        assert payload_b is not None and payload_b.codes.ref is not None
        with sip._NATIVE_REF_AUDIO_PACK_CACHE_LOCK:
            assert len(sip._NATIVE_REF_AUDIO_PACK_CACHE) == 1
        with sip._REF_AUDIO_UNPACK_CACHE_LOCK:
            assert len(sip._REF_AUDIO_UNPACK_CACHE) == 1
    finally:
        with sip._NATIVE_REF_AUDIO_PACK_CACHE_LOCK:
            sip._NATIVE_REF_AUDIO_PACK_CACHE.clear()
        with sip._REF_AUDIO_UNPACK_CACHE_LOCK:
            sip._REF_AUDIO_UNPACK_CACHE.clear()


def test_omni_model_state_run_preprocess_skips_duplicate_get_inputs_embeds() -> None:
    """Matching mm_refresh must mark embeds_refreshed without calling get_inputs_embeds twice."""
    from types import SimpleNamespace

    from vllm_omni.worker.model_states.omni_model_state import OmniModelState

    static_embeds = torch.zeros((4, 8), dtype=torch.float32)
    input_ids = torch.tensor([11, 12, 0, 0], dtype=torch.long)
    seen_infos: list[dict[str, object]] = []

    def _preprocess(input_ids, input_embeds, **info):
        seen_infos.append(dict(info))
        return input_ids, input_embeds, {}

    encoder_calls = 0

    def _get_inputs_embeds(ids, mm_embeds, mask):
        nonlocal encoder_calls
        encoder_calls += 1
        return static_embeds

    state = OmniModelState.__new__(OmniModelState)
    state.has_preprocess = True
    state.preprocess_keeps_mm_inputs = True
    state.prompt_embeds_state = None
    state._static_inputs_embeds = static_embeds
    state._has_mtp = False
    state._mtp_state = None
    state._decode_preprocess_is_identity = False
    state._preprocess_error = None
    state.encoder_runner = SimpleNamespace(get_inputs_embeds=_get_inputs_embeds)
    state.model = SimpleNamespace(
        preprocess=_preprocess,
        mrv2_reuse_empty_mm_embeddings=True,
        gpu_resident_buffer_keys=set(),
    )
    state.intermediate_buffer = SimpleNamespace(buffers=[{"req_id": "req-0"}], update=lambda *a, **k: None)
    state._stage_batched_preprocess_inputs = lambda req_indices, device: None

    # Decode step: embeds_refreshed propagates without invoking get_inputs_embeds again.
    decode_batch = SimpleNamespace(
        input_ids=input_ids,
        num_tokens=1,
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        query_start_loc_np=np.array([0, 1], dtype=np.int32),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        num_computed_tokens_np=np.array([4], dtype=np.int32),
    )
    decode_req_states = SimpleNamespace(
        prompt_len=np.array([4], dtype=np.int32),
        num_computed_tokens_np=np.array([4], dtype=np.int32),
    )
    state._mm_inputs_embeds_refreshed_key = (decode_batch, input_ids, 1, static_embeds)
    state.run_preprocess(
        decode_batch,
        {"input_ids": input_ids, "inputs_embeds": static_embeds[:1]},
        req_states=decode_req_states,
    )
    assert encoder_calls == 0
    assert len(seen_infos) == 1
    assert seen_infos[0].get("_omni_embeds_refreshed") is True

    # Prefill step: also avoids a duplicate get_inputs_embeds call.
    seen_infos.clear()
    prefill_batch = SimpleNamespace(
        input_ids=input_ids,
        num_tokens=2,
        num_reqs=1,
        idx_mapping_np=np.array([0], dtype=np.int32),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
    )
    prefill_req_states = SimpleNamespace(
        prompt_len=np.array([4], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
    )
    state._mm_inputs_embeds_refreshed_key = (prefill_batch, input_ids, 2, static_embeds)
    state.run_preprocess(
        prefill_batch,
        {"input_ids": input_ids, "inputs_embeds": static_embeds[:2]},
        req_states=prefill_req_states,
    )
    assert encoder_calls == 0
    assert len(seen_infos) == 1
    assert "_omni_embeds_refreshed" not in seen_infos[0]


def test_stage0_vision_graphs_auxiliary_lifecycle_and_oom_cleanup() -> None:
    """Vision graphs must wire through auxiliary graph hooks and clear partial buckets on failure."""
    from types import SimpleNamespace

    pytest.importorskip("vllm.model_executor.models.minicpmo5_5", exc_type=ModuleNotFoundError)
    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import (
        MiniCPMO55OmniForConditionalGeneration,
        _DuplexVisionStaticGraphCache,
    )

    assert not hasattr(MiniCPMO55OmniForConditionalGeneration, "capture_duplex_graphs")
    assert callable(getattr(MiniCPMO55OmniForConditionalGeneration, "capture_auxiliary_graphs", None))
    assert callable(getattr(MiniCPMO55OmniForConditionalGeneration, "release_auxiliary_graphs", None))

    reset_calls: list[str] = []
    sync_calls: list[int] = []

    class _FakeGraph:
        def __init__(self, name: str) -> None:
            self.name = name

        def reset(self) -> None:
            reset_calls.append(self.name)

    class _FakeStream:
        def synchronize(self) -> None:
            sync_calls.append(1)

    cache = _DuplexVisionStaticGraphCache()
    cache._streams[0] = _FakeStream()  # type: ignore[assignment]
    cache._pools[0] = object()
    cache._graphs[("k1",)] = (_FakeGraph("g1"), None, None, None, None, None)
    cache._sealed = True

    model = MiniCPMO55OmniForConditionalGeneration.__new__(MiniCPMO55OmniForConditionalGeneration)
    model.thinker = SimpleNamespace(
        _duplex_vision_graph_cache=cache,
        _duplex_vision_graph_modules=("m",),
    )

    model.release_auxiliary_graphs()
    assert reset_calls == ["g1"]
    assert sync_calls == [1]
    assert cache._graphs == {}
    assert cache._pools == {}
    assert cache._sealed is False
    assert model.thinker._duplex_vision_graph_modules == ()

    # Partial capture before OOM must reset/clear partial buckets before sealing.
    reset_calls.clear()
    cache._pools[0] = object()

    def _oom_precapture(*args, **kwargs):
        cache._graphs[("partial",)] = (_FakeGraph("partial"), None, None, None, None, None)
        raise RuntimeError("CUDA out of memory")

    cache.precapture = _oom_precapture  # type: ignore[method-assign]
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode="duplex"))
    model.config = SimpleNamespace(
        duplex_vision_encoder_cuda_graph=True,
        vision_config=SimpleNamespace(patch_size=14),
    )
    model.quant_config = None
    fake_weight = SimpleNamespace(device=torch.device("cuda", 0), dtype=torch.bfloat16)
    model.thinker = SimpleNamespace(
        _duplex_vision_graph_cache=cache,
        _enforce_eager=False,
        _duplex_max_sessions=4,
        _encode_uniform_vision_tensors=lambda *a, **k: None,
        vpm=SimpleNamespace(embeddings=SimpleNamespace(patch_embedding=SimpleNamespace(weight=fake_weight))),
        vit_merger=None,
        merger=None,
    )

    model._capture_duplex_vision_graphs()
    assert reset_calls == ["partial"]
    assert cache._graphs == {}
    assert cache._pools == {}
    assert cache._sealed is True


def test_base64_utils_validate_fast_fails_without_stdlib_fallback(monkeypatch) -> None:
    """When validate=True and pybase64 rejects ASCII input, do not re-scan with stdlib base64."""
    import base64
    import binascii
    from types import SimpleNamespace

    from vllm_omni.utils import base64_utils

    stdlib_calls: list[tuple[str, bool]] = []
    orig_b64decode = base64.b64decode

    def _counting_stdlib(data: str, *, validate: bool = False) -> bytes:
        stdlib_calls.append((data, validate))
        return orig_b64decode(data, validate=validate)

    def _fake_pybase64_decode(data: str, *, validate: bool = False) -> bytes:
        assert validate is True
        if data == "AAAA":
            return b"\x00\x00\x00"
        raise binascii.Error("invalid base64")

    monkeypatch.setattr(base64_utils, "pybase64", SimpleNamespace(b64decode=_fake_pybase64_decode))
    monkeypatch.setattr(base64_utils.base64, "b64decode", _counting_stdlib)

    assert base64_utils.b64decode("AAAA", validate=True) == b"\x00\x00\x00"
    assert stdlib_calls == []

    with pytest.raises(binascii.Error):
        base64_utils.b64decode("not!valid", validate=True)
    assert stdlib_calls == []

    # Noncanonical '=' padding delegates to stdlib even under validate=True
    # (matching the host Python version's strict-mode behavior).
    try:
        expected_pad = orig_b64decode("AAAAAAAAAAAAAAAA=", validate=True)
    except ValueError:
        with pytest.raises(binascii.Error):
            base64_utils.b64decode("AAAAAAAAAAAAAAAA=", validate=True)
    else:
        assert base64_utils.b64decode("AAAAAAAAAAAAAAAA=", validate=True) == expected_pad
    assert stdlib_calls == [("AAAAAAAAAAAAAAAA=", True)]

    # Non-validating decode still falls back to stdlib for whitespace/permissive inputs.
    stdlib_calls.clear()
    assert base64_utils.b64decode("AA\nAA", validate=False) == b"\x00\x00\x00"
    assert stdlib_calls == [("AA\nAA", False)]


def test_mrv2_mixed_batch_canvas_offset_mismatch_isolates_failing_row() -> None:
    """One mismatched Canvas offset in MRv2 prefill or decode must not break healthy sibling rows."""
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.canvas import Canvas
    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration

    def _make_thinker(sessions: dict[str, SimpleNamespace]) -> MiniCPMO55OmniForConditionalGeneration:
        thinker = MiniCPMO55OmniForConditionalGeneration.__new__(MiniCPMO55OmniForConditionalGeneration)
        thinker.model_stage = "llm"
        thinker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode="duplex"))
        thinker.slot_decoder = SimpleNamespace(spoken_end=100, non_spoken_end=101)
        thinker._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
            sessions=sessions,
            stage_padding_token_id=lambda: 0,
            image_start_token_id=20,
            image_end_token_id=21,
        )
        thinker._mrv2_sampling_infos = {}
        thinker._minicpmo45_duplex_request_sessions = {}
        thinker._preprocess_batch_mrv2 = lambda req_infos, device: None
        thinker._commit_minicpmo45_duplex_pending_samples = lambda session_ids=None: None
        return thinker

    # 1. Mixed-batch prefill: row 0 healthy (start=0), row 1 mismatched (start=5, offset=0).
    healthy_embed = torch.full((1, 4), 7.0, dtype=torch.float32)
    bad_embed = torch.full((1, 4), 9.0, dtype=torch.float32)
    s_ok = SimpleNamespace(
        staged_prefill=((1, 2), {"success": True, "inputs_embeds": healthy_embed, "input_token_ids": [11]}),
        prepared_append_identity="id-ok",
        canvas_identity="id-ok",
        canvas=Canvas.build(0, 0, [11], [], 20, 21),
        window_enabled=False,
        tools_enabled=False,
    )
    s_bad = SimpleNamespace(
        staged_prefill=((1, 2), {"success": True, "inputs_embeds": bad_embed, "input_token_ids": [11]}),
        prepared_append_identity="id-bad",
        canvas_identity="id-bad",
        canvas=Canvas.build(5, 0, [11], [], 20, 21),
        window_enabled=False,
        tools_enabled=False,
    )
    thinker = _make_thinker({"s-ok": s_ok, "s-bad": s_bad})
    input_ids = torch.zeros(2, dtype=torch.int64)
    input_embeds = torch.zeros((2, 4), dtype=torch.float32)
    prefill_rows = [
        (
            0,
            1,
            {
                "req_id": "req-ok",
                "_omni_num_computed_tokens": 0,
                "_omni_prompt_len": 1,
                "duplex": {"data_plane": True, "session_id": "s-ok", "epoch": 1, "seq": 2, "payload": {}},
            },
        ),
        (
            1,
            1,
            {
                "req_id": "req-bad",
                "_omni_num_computed_tokens": 0,
                "_omni_prompt_len": 1,
                "duplex": {"data_plane": True, "session_id": "s-bad", "epoch": 1, "seq": 2, "payload": {}},
            },
        ),
    ]
    out_prefill = thinker.preprocess_prefill_rows_mrv2(
        entries=prefill_rows,
        input_ids=input_ids,
        input_embeds=input_embeds,
    )
    assert out_prefill[0] is not None and "canvas_positions" in out_prefill[0]
    assert out_prefill[1] is None
    assert s_ok.staged_prefill is None
    assert s_bad.staged_prefill is not None
    assert torch.equal(input_embeds[0], healthy_embed[0])
    assert int(input_ids[0].item()) == 11
    assert "req-ok" in thinker._mrv2_sampling_infos
    assert "req-bad" not in thinker._mrv2_sampling_infos

    # 2. Mixed-batch decode: row 0 healthy (start=0, offset=1), row 1 mismatched (start=5, offset=1).
    d_ok = SimpleNamespace(canvas=Canvas.build(0, 0, [11], [], 20, 21))
    d_bad = SimpleNamespace(canvas=Canvas.build(5, 0, [11], [], 20, 21))
    thinker_dec = _make_thinker({"d-ok": d_ok, "d-bad": d_bad})
    req_infos = [
        {
            "req_id": "dec-ok",
            "_omni_embeds_refreshed": True,
            "_omni_num_computed_tokens": 1,
            "_omni_prompt_len": 1,
            "duplex": {"data_plane": True, "session_id": "d-ok"},
        },
        {
            "req_id": "dec-bad",
            "_omni_embeds_refreshed": True,
            "_omni_num_computed_tokens": 1,
            "_omni_prompt_len": 1,
            "duplex": {"data_plane": True, "session_id": "d-bad"},
        },
    ]
    _, _, updates = thinker_dec.preprocess_decode_batch_mrv2(
        input_ids=torch.zeros(2, dtype=torch.int64),
        input_embeds=torch.zeros((2, 4), dtype=torch.float32),
        req_infos=req_infos,
    )
    assert updates[0] is not None and "canvas_positions" in updates[0]
    assert updates[1] is None
    assert "dec-ok" in thinker_dec._mrv2_sampling_infos
    assert "dec-bad" not in thinker_dec._mrv2_sampling_infos
