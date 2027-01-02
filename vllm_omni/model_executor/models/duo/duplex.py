# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame-v5 causal-base Duo duplex plugin with transactional PendingBlock admission."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as re
import torch

from vllm_omni.diffusion.models.duo import bundle as _b
from vllm_omni.diffusion.models.duo.bundle import DUO_1_0_INTENT_ADAPTER_SHA256, parse_json_strict, sha256_file
from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan
from vllm_omni.engine.duplex.plugin import DuplexModelPlugin, DuplexRuntimeConfigError, PartialStageForward
from vllm_omni.model_executor.models.duo import frame_v5 as _f5
from vllm_omni.model_executor.models.duo import session as _s
from vllm_omni.model_executor.models.duo.frame_v5 import NativeFrameV5Serializer, bind_intent_protocol
from vllm_omni.model_executor.models.duo.media import FRAMES_PER_BLOCK, prepare_camera_frames
from vllm_omni.model_executor.stage_input_processors.duo import multimodal_payload

CAUSAL_SAMPLING_STAGE, CAUSAL_SAMPLING_STEPS, CAUSAL_FLOW_SHIFT = "causal", 50, 1.0
_CONTROL_RE = re.compile(r"<(?:\|[^|]*\||speak|wait|blank|chunk_\d+|emo_[^>]+)>")
_BIND_KEYS = (
    ("intent_training_protocol_manifest", "protocol_manifest_path"),
    ("expected_protocol_manifest_sha256", "expected_protocol_manifest_sha256"),
    ("expected_adapter_model_sha256", "expected_adapter_model_sha256"),
    ("intent_c2_clock_off", "c2_path"),
    ("intent_profile", "profile"),
)
_PROFILE_ADAPTER_SHA = {"1.0": DUO_1_0_INTENT_ADAPTER_SHA256, "1.2": _b.DUO_1_2_INTENT_ADAPTER_SHA256}
_CAP_TRUE = (
    "supports_input_append supports_core_resumable_request supports_concurrent_turn_requests "
    "supports_stage_resumption supports_scheduler_native_append supports_model_internal_state "
    "supports_independent_io_streams supports_realtime_endpoint supports_session_lease supports_session_resume"
).split()
_CAP_BASE: dict[str, Any] = {
    **dict.fromkeys(_CAP_TRUE, True),
    "supports_replace_latest_chunk": False,
    "supports_reencode_context": False,
    "required_input_modalities": frozenset(),
    "session_admission_mode": "engine_managed",
    "adapter_patterns": ["frame_v5_append"],
    "signal_sources": ["client_event", "server_policy"],
    "stage_handoff_transport": "inline_tensor_payload",
    "chunk_period_ms": round(FRAMES_PER_BLOCK * 1000 / 24),
    "target_barge_in_latency_ms": None,
}
_SAMPLING_SPEC = (
    ("realization_sampling_stage", "sampling_stage", CAUSAL_SAMPLING_STAGE),
    ("realization_num_inference_steps", "sampling_steps", CAUSAL_SAMPLING_STEPS),
    ("realization_flow_shift", "flow_shift", CAUSAL_FLOW_SHIFT),
)


@dataclass
class BlankWaitGuard:
    """Per-call policy for staying quiet after an answered user turn."""

    threshold: int = 4
    seen_user: bool = False
    waits_after_reply: int | None = None

    def __post_init__(self) -> None:
        if type(self.threshold) is not int or self.threshold < 0:
            raise ValueError("intent_blank_wait_threshold must be a nonnegative integer")

    def begin_block(self, *, has_text: bool) -> bool:
        if has_text:
            self.seen_user, self.waits_after_reply = True, None
            return False
        w = self.waits_after_reply
        return bool(self.threshold) and (not self.seen_user or (w is not None and w >= self.threshold))

    def record(self, *, waited: bool, text: str) -> None:
        if not self.threshold or not self.seen_user:
            return
        if self.waits_after_reply is not None:
            self.waits_after_reply = self.waits_after_reply + 1 if waited else 0
        elif not waited and any(c.isalnum() for c in _CONTROL_RE.sub("", text)):
            self.waits_after_reply = 0


def _cfg_req(cond: bool, msg: str) -> None:
    if not cond:
        raise DuplexRuntimeConfigError(msg)


def _check_bias(v: Any) -> float:
    _cfg_req(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1e6, "Bad bias")
    return float(v)


def _validate_causal_sampling(opts: Mapping[str, object]) -> tuple[str, int, float]:
    for pk, ak, exp in _SAMPLING_SPEC:
        p, a = opts.get(pk), opts.get(ak)
        _cfg_req(p is None or a is None or (p == a and type(p) is not bool and type(a) is not bool), f"Conflict {pk}")
        v = exp if p is None and a is None else (a if p is None else p)
        ok = (
            (not isinstance(v, bool) and isinstance(v, (int, float)) and float(v) == exp)
            if isinstance(exp, float)
            else (type(v) is type(exp) and v == exp)
        )
        _cfg_req(ok, "Requires causal/50/1.0")
    return CAUSAL_SAMPLING_STAGE, CAUSAL_SAMPLING_STEPS, CAUSAL_FLOW_SHIFT


def _extract_user_text(msg: Mapping[str, object]) -> str:
    c = msg.get("content", "")
    if isinstance(c, str) or not isinstance(c, list):
        return c if isinstance(c, str) else ""
    parts = [
        p.get("text") or p.get("transcript") or ""
        for p in c
        if isinstance(p, Mapping) and p.get("type") in ("text", "input_text", "audio_url")
    ]
    return "\n".join(t for t in parts if isinstance(t, str) and t)


class DuoDuplexPlugin(DuplexModelPlugin):
    plugin_id = "duo"
    uses_resumable_mm_preprocessing: bool = True
    defers_unreleased_video_commits: bool = True
    private_runtime_config_keys = frozenset({"reference", "adapter_path", "model", "assistant_description"})

    def __init__(self, encode_audio: object) -> None:
        del encode_audio
        self.data_plane = _s.DuoDataPlane()
        self.processor: Any = None
        self.tokenizer: Any = None
        self.reference: Any = None
        self.options: dict[str, Any] = {}
        self.is_duo_1_2 = self.c2_clock_off = False
        self._incarnation_seq = 0
        self.intent_stage_id, self.realization_stage_id, self.codec_stage_id = 0, 1, 2
        self._processor_lock = asyncio.Lock()

    def configure_pipeline(self, pipeline_config) -> None:
        super().configure_pipeline(pipeline_config)
        stages = {s.model_stage: s.stage_id for s in pipeline_config.stages}
        self.intent_stage_id, self.realization_stage_id = stages["intent"], stages["realization"]
        self.codec_stage_id = self.data_plane.codec_stage_id = stages["codec"]

    def _allocate_session_key(self, session_id: str, epoch: int, tenant: str = "official-duplex") -> tuple[int, str]:
        self._incarnation_seq += 1
        return self._incarnation_seq, f"{tenant}:{session_id}/epoch/{epoch}/inc/{self._incarnation_seq}"

    def model_state_stage_ids(self) -> frozenset[int]:
        return frozenset((self.realization_stage_id, self.codec_stage_id))

    def create_session_state(self) -> _s.DuoSessionState:
        return _s.DuoSessionState(audio_buffer=_s.DuoInputBuffer(max_frames=FRAMES_PER_BLOCK))

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        m = max_sessions > 1
        return DuplexCapabilities(**_CAP_BASE, supports_multi_session=m, supports_multi_session_same_replica=m)

    @staticmethod
    def _validate_worker_config(model_config, tokenizer) -> str:
        _cfg_req(model_config is not None, "Realization requires its Intent model configuration")
        hf = model_config.hf_config
        ad_dir, prof = getattr(hf, "intent_adapter_path", None), getattr(tokenizer, "duplex_intent_profile", None)
        _cfg_req(isinstance(ad_dir, (str, Path)) and bool(ad_dir), "Intent worker requires fixed Step16 adapter")
        _cfg_req(getattr(hf, "duo_forbidden_token_ids", None) == _f5.forbidden_token_ids(tokenizer), "Mask mismatch")
        _cfg_req(prof in _PROFILE_ADAPTER_SHA, f"Unsupported bound Intent profile: {prof!r}")
        assert isinstance(prof, str) and isinstance(ad_dir, (str, Path))
        spec, ad_root = getattr(tokenizer, "duplex_release_spec", None), Path(ad_dir)
        checks = [("adapter_model.safetensors", spec.adapter_model_sha256 if spec else _PROFILE_ADAPTER_SHA[prof])]
        if spec is not None:
            checks += [
                ("adapter_config.json", spec.adapter_config_sha256),
                ("tokenizer.json", spec.tokenizer_json_sha256),
            ]
        for fname, exp in checks:
            p = ad_root / fname
            _cfg_req(p.is_file() and sha256_file(p) == exp, f"Worker adapter {fname} differs from pinned release")
        wc2 = getattr(hf, "intent_c2_clock_off", None)
        if prof == "1.2":
            c2 = Path(wc2) if isinstance(wc2, (str, Path)) and wc2 else None
            _cfg_req(c2 is not None and c2.is_file() and sha256_file(c2) == _b.DUO_1_2_INTENT_C2_SHA256, "C2 mismatch")
        else:
            _cfg_req(wc2 is None, "Duo 1.0 rejects worker intent_c2_clock_off")
        return prof

    async def prepare_runtime_config(self, config, *, model_config):
        self.validate_client_extra_body(config.extra_body)
        async with self._processor_lock:
            if self.processor is None:
                path = os.environ.get("VLLM_OMNI_DUO_SESSION_CONFIG")
                _cfg_req(bool(path), "Server must set VLLM_OMNI_DUO_SESSION_CONFIG")
                opts = await asyncio.to_thread(parse_json_strict, Path(str(path)))
                _cfg_req(isinstance(opts, dict), "VLLM_OMNI_DUO_SESSION_CONFIG must be a JSON object")
                _validate_causal_sampling(opts)
                if "intent_blank_wait_threshold" in opts:
                    BlankWaitGuard(opts["intent_blank_wait_threshold"])
                if "intent_question_speak_bias" in opts:
                    _check_bias(opts["intent_question_speak_bias"])
                fin, win = opts.get("finite_model_blocks"), opts.get("intent_window_tokens", 32768)
                ok_fin = fin is None or (type(fin) is int and fin >= 1)
                ok_pv = opts.get("intent_system_prompt_version", "v2") in ("legacy", "v2")
                _cfg_req(ok_pv and ok_fin and type(win) is int and win >= 1, "Invalid Duo session options")
                from transformers import AutoProcessor, AutoTokenizer

                tok = await asyncio.to_thread(AutoTokenizer.from_pretrained, opts["tokenizer"])
                bkw = {kw: opts[opt] for opt, kw in _BIND_KEYS if opts.get(opt) is not None}
                mpath = opts["intent_protocol_manifest"]
                await asyncio.to_thread(bind_intent_protocol, tok, opts["tokenizer"], mpath, **bkw)
                proc = await asyncio.to_thread(AutoProcessor.from_pretrained, opts["processor"])
                ref = await asyncio.to_thread(
                    torch.load, opts["reference_latent"], map_location="cpu", weights_only=True
                )
                ok_ref = isinstance(ref, torch.Tensor) and ref.ndim == 4 and ref.shape[:2] == (24, 1)
                _cfg_req(ok_ref and bool(torch.isfinite(ref).all()), "Invalid reference latent")
                prof = await asyncio.to_thread(self._validate_worker_config, model_config, tok)
                self.options, self.tokenizer, self.reference, self.processor = opts, tok, ref, proc
                self.max_rows, self.eos = min(model_config.max_model_len, win), tok.convert_tokens_to_ids("<|im_end|>")
                self.is_duo_1_2 = self.c2_clock_off = prof == "1.2"
        return self.runtime_config_for_update(config, {})

    def runtime_config_for_update(self, config, current):
        self.validate_client_extra_body(config.extra_body)
        from vllm_omni.protocol.realtime.formats import parse_realtime_audio_format, realtime_output_format

        ok_base = realtime_output_format(config.response_format) == "pcm16" and config.speed in (None, 1, 1.0)
        _cfg_req(ok_base, "Realization synchronized AV requires pcm16 at native speed")
        extra = config.extra_body or {}
        req, out = extra.get("realtime_session_payload", {}), (extra.get("realtime_audio") or {}).get("output")
        checks = [(req.get("output_audio_format") or req.get("response_format"), None)]
        if isinstance(out, Mapping) and out:
            sr_opt = out.get("sample_rate_hz") or out.get("sample_rate")
            checks.append((out.get("format", config.response_format), sr_opt))
        for raw_fmt, sr in checks:
            if raw_fmt is not None:
                fmt, rate = parse_realtime_audio_format(raw_fmt)
                _cfg_req(fmt == "pcm16" and (rate or sr) in (None, 32000), "Realization AV requires pcm16 at 32000 Hz")
        seed = extra.get("realization_seed", current.get("generation_seed"))
        wait_until = extra.get("realization_wait_until_block", current.get("wait_until_block", 0))
        _cfg_req(seed is None or (type(seed) is int and 0 <= seed <= 2**32 - 1), "Invalid realization_seed")
        _cfg_req(type(wait_until) is int and wait_until >= 0, "realization_wait_until_block must be nonnegative int")
        init_txt = config.initial_user_text or extra.get("duplex_initial_user_text")
        max_toks = min(config.max_tokens or 128, 128)
        return {
            "generation_seed": seed,
            "wait_until_block": wait_until,
            "initial_user_text": init_txt,
            "max_tokens": max_toks,
        }

    def configure_sampling_params(self, *, runtime_config, defaults):
        from vllm.sampling_params import RequestOutputKind

        stage, steps, shift = _validate_causal_sampling(self.options)
        real_extra = {"realization_sampling_stage": stage, "sampling_steps": steps, "flow_shift": shift}
        params = []
        for sid, val in enumerate(defaults):
            val = val.clone()
            if sid == self.intent_stage_id:
                val.temperature, val.detokenize, val.max_tokens = 0.0, False, runtime_config.get("max_tokens", 128)
                val.allowed_token_ids, val.output_kind = None, RequestOutputKind.CUMULATIVE
                if self.tokenizer is not None:
                    val.stop_token_ids = [self.eos]
            elif sid == self.realization_stage_id:
                val.num_inference_steps = steps
                val.extra_args = {**(getattr(val, "extra_args", None) or {}), **real_extra}
            params.append(val)
        return tuple(params)

    def prepare_prompt_config(self, config, *, state, payload):
        del payload
        return {**config, "realization_session_state": state}

    def _initialize_epoch(self, state: _s.DuoSessionState, request_id: str | None, fence, runtime_config) -> None:
        state.close()
        state.fence, state.request_id = fence.epoch, request_id
        state.incarnation, state.session_id = self._allocate_session_key(fence.session_id, fence.epoch, state.tenant)
        state.next_block = state.ledger_len = state.sampled_rows = 0
        state.generation_seed = runtime_config.get("generation_seed")
        state.first_utterance_seen = state.first_utterance_complete = False
        wait_opt = self.options.get("wait_for_user_speech") or self.options.get("wait_until_first_utterance_complete")
        state.waiting_for_user = bool(wait_opt)
        state.blank_wait = BlankWaitGuard(self.options.get("intent_blank_wait_threshold", 4 if self.is_duo_1_2 else 0))
        state.connector = (
            None if request_id is None else _s.H50Connector(request_id, fence.epoch, max_rows=self.max_rows)
        )
        state.reference = self.reference
        pver = self.options.get("intent_system_prompt_version", "v2" if self.is_duo_1_2 else "legacy")
        state.serializer = NativeFrameV5Serializer(
            self.tokenizer,
            self.processor,
            assistant_description=self.options["assistant_description"],
            total_frames=self.max_rows * FRAMES_PER_BLOCK,
            system_message=self.options.get("system_message"),
            prompt_version=pver,
        )
        state.phase = _s.BlockPhase.READY

    def _ensure_epoch(self, state: _s.DuoSessionState, request_id: str, fence, runtime_config) -> None:
        if state.fence != fence.epoch:
            self._initialize_epoch(state, request_id, fence, runtime_config)
        elif state.request_id is None:
            state.request_id, state.connector = (
                request_id,
                _s.H50Connector(request_id, fence.epoch, max_rows=self.max_rows),
            )

    async def prepare_append_plan(self, **kwargs):
        state, fence = kwargs["session_config"]["realization_session_state"], kwargs["fence"]
        self._ensure_epoch(state, kwargs["request_id"], fence, kwargs["runtime_config"])
        conn, BP = state.connector, _s.BlockPhase
        _cfg_req(
            state.fence == fence.epoch and state.phase == BP.READY and conn is not None and not conn.closed,
            "Epoch unavailable",
        )
        state.phase = BP.PREPARING
        try:
            frames, sz = kwargs["payload"].get("video_frames") or [], self.options.get("camera_frame_size")
            rgb = await asyncio.to_thread(prepare_camera_frames, frames, state.last_frames, sz)
            _cfg_req(
                state.fence == fence.epoch and state.phase == BP.PREPARING and not state.connector.closed,
                "Epoch cancelled",
            )
            return self.plan_append(**kwargs, prepared_rgb=rgb)
        except BaseException:
            if state.fence == fence.epoch and state.phase == BP.PREPARING:
                state.pending, state.phase = None, BP.READY
            raise

    @staticmethod
    def _collect_new_user_text(state: _s.DuoSessionState, sc: Mapping[str, Any], rc: Mapping[str, Any]):
        iids, sids = sc.get("conversation_item_ids") or (), sc.get("conversation_user_source_ids") or {}
        init = rc.get("initial_user_text")
        out, pending = ([init] if state.next_block == 0 and init else []), {}
        for idx, msg in enumerate(sc.get("conversation", ())):
            if not isinstance(msg, Mapping) or msg.get("role") != "user":
                continue
            iid = iids[idx] if idx < len(iids) else None
            key = ("src", sids[iid]) if iid in sids else (("item", iid) if iid is not None else ("idx", idx))
            txt, prev = _extract_user_text(msg), state.consumed_user_texts.get(key, "")
            if txt and txt != prev:
                if delta := (txt[len(prev) :].strip() if prev and txt.startswith(prev) else txt):
                    out.append(delta)
                pending[key] = txt
        return "\n".join(p for p in out if p), pending

    def plan_append(
        self,
        *,
        request_id,
        fence,
        session_config,
        runtime_config,
        seq,
        turn_seq,
        payload,
        final,
        sampling_params,
        prepared_rgb=None,
    ):
        del seq, turn_seq
        _cfg_req(bool(final) and isinstance(payload, Mapping), "Realization requires committed causal observations")
        self.data_plane.begin_request(request_id)
        state: _s.DuoSessionState = session_config["realization_session_state"]
        self._ensure_epoch(state, request_id, fence, runtime_config)
        BP = _s.BlockPhase
        _cfg_req(state.phase != BP.FINISHED, "Realization epoch reached final block; reopen to continue")
        _cfg_req(
            state.connector is not None and not state.connector.closed and state.phase != BP.CLOSED, "Invalid epoch"
        )
        _cfg_req(state.phase in (BP.READY, BP.PREPARING) and state.pending is None, "Block owns credit")
        try:
            frames, sz = payload.get("video_frames") or [], self.options.get("camera_frame_size")
            rgb = prepared_rgb if prepared_rgb is not None else prepare_camera_frames(frames, state.last_frames, sz)
        except ValueError as exc:
            raise DuplexRuntimeConfigError(str(exc)) from exc
        text, pending_user = self._collect_new_user_text(state, session_config, runtime_config)
        ids, has_text = self.tokenizer.encode(text, add_special_tokens=False), bool(text.strip())
        wu = runtime_config.get("wait_until_block", 0)
        waiting, seen, complete = state.waiting_for_user, state.first_utterance_seen, state.first_utterance_complete
        if self.options.get("wait_until_first_utterance_complete", False) and not wu:
            if not complete:
                seen = seen or has_text
                if seen and (not has_text or not payload.get("is_speech")):
                    complete, waiting = True, False
        elif has_text:
            waiting = False
        bw = state.blank_wait
        probe = BlankWaitGuard(bw.threshold, bw.seen_user, bw.waits_after_reply)
        pre = bool(waiting or state.next_block < wu or probe.begin_block(has_text=has_text))
        wflags = (waiting, seen, complete, (probe.seen_user, probe.waits_after_reply))
        frag = state.serializer.fragment(rgb, frame_start=state.next_block * FRAMES_PER_BLOCK, user_token_ids=ids)
        extra_args = {k: v for k, v in (sampling_params.extra_args or {}).items() if k != "realization_action"}
        tok_id, max_body = self.tokenizer.convert_tokens_to_ids, runtime_config["max_tokens"]
        if pre:
            wait_id = tok_id("<wait>")
            frag.prompt["prompt_token_ids"].append(wait_id)
            frag.expected_token_ids.append(wait_id)
            sampling_params.allowed_token_ids, sampling_params.max_tokens = [self.eos], 1
        else:
            sampling_params.allowed_token_ids, sampling_params.max_tokens = None, max_body + 1
        start = state.ledger_len + len(frag.expected_token_ids)
        _cfg_req(start + sampling_params.max_tokens <= self.max_rows, "Realization Intent context exhausted")
        if not pre:
            strength = _check_bias(self.options.get("intent_question_speak_bias", 0.5 if self.is_duo_1_2 else 0.0))
            bias = _f5.question_speak_bias(text, strength)
            act = {"start": start, "limit": max_body, "wait": tok_id("<wait>"), "speak": tok_id("<speak>")}
            extra_args["realization_action"] = {**act, "speak_bias": bias, "eos": self.eos}
        if self.c2_clock_off:
            extra_args["intent_first_user"] = len(state.serializer.prefix)
        sampling_params.extra_args = extra_args
        tid = getattr(fence, "turn_id", None)
        turn = tid if tid is not None else session_config.get("turn_id")
        exp = list(frag.expected_token_ids)
        state.pending = _s.PendingBlock(state.next_block, frag, exp, pre, max_body, pending_user, rgb, wflags, turn)
        state.request_id, state.phase = request_id, BP.PREPARING
        self.data_plane.bind_state(request_id, state)
        return DuplexAppendPlan(prompt=frag.prompt)

    def commit_append_plan(self, request_id: str) -> None:
        state = self.data_plane.states.get(request_id)
        if not isinstance(state, _s.DuoSessionState) or state.pending is None or state.phase != _s.BlockPhase.PREPARING:
            return
        blk = state.pending
        if blk.pending_user_texts:
            state.consumed_user_texts.update(blk.pending_user_texts)
            blk.pending_user_texts.clear()
        state.last_frames = blk.proposed_last_frames
        state.waiting_for_user, state.first_utterance_seen, state.first_utterance_complete, bw = blk.proposed_wait_flags
        state.blank_wait.seen_user, state.blank_wait.waits_after_reply = bw
        state.phase = _s.BlockPhase.INTENT

    def rollback_append_plan(self, request_id: str) -> None:
        state = self.data_plane.states.get(request_id)
        if isinstance(state, _s.DuoSessionState) and state.phase == _s.BlockPhase.PREPARING:
            state.pending, state.phase = None, _s.BlockPhase.READY

    def decide_output(self, **kwargs):
        return None

    def release_concurrent_turn_requests(self, *, stage_id, segment_finished, output, context, streaming_context=None):
        del stage_id, segment_finished, output, context, streaming_context
        return False

    def plan_partial_stage_output(self, orchestrator, stage_id, replica_id, output, req_state):
        del orchestrator, replica_id
        if stage_id not in (self.intent_stage_id, self.realization_stage_id):
            return None
        if (state := self.data_plane.states.get(output.request_id)) is None:
            return None
        drop = PartialStageForward(output, is_final_update=True, forward=False)
        if stage_id == self.intent_stage_id:
            ok = isinstance(state, _s.DuoSessionState) and state.phase == _s.BlockPhase.INTENT
            return (
                self._plan_intent_output(state, output, req_state)
                if ok and output.request_id == state.request_id
                else drop
            )
        ok_r = isinstance(state, _s.DuoChunkState) and state.owner.phase == _s.BlockPhase.REALIZATION
        if not (ok_r and state.owner.pending is not None and state.owner.pending.child_request_id == output.request_id):
            return drop
        assert isinstance(state, _s.DuoChunkState)
        return self._plan_realization_output(state, output)

    def _plan_intent_output(self, state: _s.DuoSessionState, output, req_state):
        blk, conn = state.pending, state.connector
        assert blk is not None and conn is not None and state.request_id is not None and state.session_id is not None
        try:
            mm = multimodal_payload(output)
        except ValueError:
            mm = None
        if mm:
            conn.append_snapshot(mm, request_id=state.request_id, fence=state.fence)
        seg_fin = req_state is not None and req_state.streaming.segment(self.intent_stage_id).finished
        if not (bool(output.finished) or seg_fin):
            return PartialStageForward(output, is_final_update=False, forward=False)
        if len(getattr(output, "outputs", ()) or ()) != 1:
            raise ValueError("Intent must produce exactly one completion")
        all_sampled = list(output.outputs[0].token_ids)
        if len(all_sampled) < state.sampled_rows:
            raise ValueError("Intent sampled token cursor moved backwards")
        tok_id = self.tokenizer.convert_tokens_to_ids
        wait_id, speak_id = tok_id("<wait>"), tok_id("<speak>")
        gen = all_sampled[state.sampled_rows :]
        waited, body_ids = _f5.validate_completed_action(
            gen,
            prefilled_wait=blk.prefilled_wait,
            wait_id=wait_id,
            speak_id=speak_id,
            eos_id=self.eos,
            max_body_tokens=blk.max_body_tokens,
        )
        seg_exp = blk.expected_token_ids if blk.prefilled_wait else blk.expected_token_ids + body_ids
        exp_total = state.ledger_len + len(seg_exp)
        if conn.computed_rows != exp_total:
            raise ValueError(f"Computed H50 ledger mismatch: {conn.computed_rows} vs {exp_total}")
        conn.validate_token_ids(range(state.ledger_len, exp_total), seg_exp)
        frag = blk.fragment
        shared = conn.select_shared_once(frag.shared_offsets, frag.shared_token_ids)
        body = conn.select(range(exp_total - (1 if blk.prefilled_wait else len(body_ids)), exp_total), body_ids)
        dids = [t for t in body_ids if t not in (wait_id, speak_id)]
        display = "" if waited else _CONTROL_RE.sub("", self.tokenizer.decode(dids, skip_special_tokens=True))

        from vllm_omni.diffusion.models.duo.assembly import assemble_condition
        from vllm_omni.diffusion.models.duo.contracts import RealizationConditionTicket, condition_to_wire

        base_seed = self.options.get("seed", 42) if state.generation_seed is None else state.generation_seed
        scope = (
            "explicit"
            if state.generation_seed is not None
            else self.options.get("noise_seed_session_id", state.session_id)
        )
        seed = int(hashlib.sha256(f"{base_seed}:{scope}:{blk.block}".encode()).hexdigest()[:15], 16)
        final = type(fin := self.options.get("finite_model_blocks")) is int and fin == blk.block + 1
        tkt = RealizationConditionTicket(state.session_id, state.fence, blk.block, state.tenant)
        rope = self.options.get("realization_rope", "new")
        cond = assemble_condition(
            tkt,
            reference=state.reference,
            shared=shared,
            body=body,
            shared_lengths=frag.shared_lengths,
            seed=seed,
            final=final,
            rope=rope,
        )
        conn.release_segment()
        if not blk.prefilled_wait and state.blank_wait.threshold > 0:
            state.blank_wait.record(waited=waited, text=display)
        state.ledger_len, state.sampled_rows = exp_total, len(all_sampled)
        cid = f"{state.request_id}-inc{state.incarnation}-block{blk.block}"
        blk.child_request_id, blk.action, blk.display_text = cid, "wait" if waited else "speak", display
        blk.final, blk.fragment = final, None
        self.data_plane.bind_state(cid, _s.DuoChunkState(cid, state, blk.block))
        state.phase = _s.BlockPhase.REALIZATION
        out = copy.copy(output)
        out.request_id, out.custom_output = cid, {"realization_condition": condition_to_wire(cond)}
        return PartialStageForward(
            out, is_final_update=True, child_request_id=cid, model_state_session_key=state.session_id
        )

    def _plan_realization_output(self, chunk: _s.DuoChunkState, output):
        _, steps, _ = _validate_causal_sampling(self.options)
        owner = chunk.owner
        assert owner.pending is not None
        mm = multimodal_payload(output)
        assert isinstance(mm, dict)
        route = {"session_id": owner.session_id, "fence": owner.fence, "block": chunk.next_block}
        route |= {"child_request_id": chunk.request_id, "expected_denoise_nfe": steps, "tenant": owner.tenant}
        route |= {
            "height": owner.reference.shape[2] * 16,
            "width": owner.reference.shape[3] * 16,
            "final": owner.pending.final,
        }
        mm["realization_codec_route"] = route
        owner.phase = _s.BlockPhase.CODEC
        return PartialStageForward(output, is_final_update=True, model_state_session_key=owner.session_id)
