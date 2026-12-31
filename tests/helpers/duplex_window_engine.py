# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 Stage 0 without a GPU: the real scheduler and the real worker input code, joined by a fake KV cache.

The scheduler, its KV block pool and the window policy are production code, and so are the worker's
``on_scheduler_output``, ``preprocess`` and unit history. Only the forward is missing: every scheduled row writes its
token id into ``Worker.kv`` at its position, so a test can read which rows a session attends to.

``Worker.replies`` holds the tokens the model answers each (request id, seq) with, terminator last. After those it
samples ``LOOKAHEAD``, which the scheduler has to drop.
"""

from __future__ import annotations

import base64
import copy
from collections import deque
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch

from tests.helpers.duplex_scheduler import make_engine_duplex_scheduler
from tests.model_executor.models.minicpmo_4_5.helpers import stage0_vision_runtime
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import INTERRUPTION_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.outputs import OmniModelRunnerOutput

# isort: off
from vllm.sampling_params import SamplingParams
from vllm.v1.request import Request, RequestStatus
# isort: on

UNIT, UNIT_END, LISTEN, SPEAK, TTS_BOS, CHUNK_EOS, CHUNK_TTS_EOS, TURN_EOS = 1, 2, 3, 4, 5, 8, 9, 10
LOOKAHEAD = 99
CONTEXT = [200, 201, 202, 203, 204, 205, 206]
HIGH, LOW = 120, 80


def request_id(session: str, epoch: int = 0) -> str:
    encoded = base64.urlsafe_b64encode(session.encode()).decode().rstrip("=")
    return f"duplex-s.{encoded}.e.{epoch}.r.stage0"


class Worker:
    """The model runner's bookkeeping for one stage, around the model's own duplex hooks."""

    def __init__(self) -> None:
        self.helper = stage0_vision_runtime()
        self.helper.sessions = {}
        self.helper._carried_window_units = {}
        self.helper._replay_sources = {}
        self.helper._replay_windows = {}
        self.helper._handed_window_units = {}
        self.helper._prefetched_vision = {}
        self.model = SimpleNamespace(
            model_stage="llm",
            model=None,
            _minicpmo45_duplex_data_plane_helper=self.helper,
            _duplex_data_plane_helper=lambda: self.helper,
            _minicpmo45_duplex_session_state=self._session_state,
            _minicpmo45_duplex_prefill_kwargs=MiniCPMO45OmniForConditionalGeneration._minicpmo45_duplex_prefill_kwargs,
            _minicpmo45_duplex_request_sessions={},
            _commit_minicpmo45_duplex_pending_samples=lambda **kwargs: None,
            get_input_embeddings=self.helper.stage_model.embed,
        )
        self.model._minicpmo45_duplex_request_session_map = lambda: self.model._minicpmo45_duplex_request_sessions
        self.rows: dict[str, SimpleNamespace] = {}
        self.kv: dict[str, list[int]] = {}
        self.replies: dict[tuple[str, int], list[int]] = {}
        self.sampled: list[tuple[str, int, int]] = []
        self.prefilled: list[tuple[str, int, int]] = []

    def _session_state(self, helper, session_id, duplex):
        state = helper.sessions.get(session_id)
        if state is None:
            state = helper.sessions[session_id] = _MiniCPMO45Stage0SessionState(
                session_id=session_id, window_enabled=True
            )
            embeds = [helper._embed_token(token) for token in CONTEXT]
            state.context_embeds, state.context_token_ids = embeds, list(CONTEXT)
            state.context_prefix_embeds, state.context_prefix_token_ids = list(embeds), list(CONTEXT)
            helper.restore_window_units(state)
        return state

    def _reply(self, row, count: int) -> list[int]:
        reply = self.replies[row.req_id, row.seq]
        out = reply[row.answered : row.answered + count]
        out += [LOOKAHEAD] * (count - len(out))
        row.answered += count
        return out

    def execute(self, output, starts: dict[str, int]) -> OmniModelRunnerOutput:
        MethodType(MiniCPMO45OmniForConditionalGeneration.on_scheduler_output, self.model)(output)
        if output.finished_req_ids:
            MethodType(MiniCPMO45OmniForConditionalGeneration.on_requests_finished, self.model)(output.finished_req_ids)
        for rid in [*output.finished_req_ids, *(output.preempted_req_ids or ())]:
            self.rows.pop(rid, None)
        for data in output.scheduled_new_reqs:
            duplex = copy.deepcopy(data.model_intermediate_buffer["duplex"])
            self.rows[data.req_id] = SimpleNamespace(
                req_id=data.req_id,
                tokens=list(data.prefill_token_ids),
                prefill=len(data.prefill_token_ids),
                prompt_len=len(data.prompt_token_ids),
                duplex=duplex,
                seq=duplex["seq"],
                answered=len(data.prefill_token_ids) - len(data.prompt_token_ids),
            )
            self.kv[data.req_id] = self.kv.get(data.req_id, [])[: data.num_computed_tokens]
        req_ids = list(output.num_scheduled_tokens)
        sampled, errors = [], {}
        for rid in req_ids:
            row, start, count = self.rows[rid], starts[rid], output.num_scheduled_tokens[rid]
            if start >= row.prefill:
                drafts = len(output.scheduled_spec_decode_tokens.get(rid, ()))
                left = len(self.replies[rid, row.seq]) - row.answered
                out = self._reply(row, 1 + max(0, min(drafts, left - 1)))
                fed = [row.tokens[-1], *out[:-1]]
                row.tokens += out
                del self.kv[rid][len(row.tokens) - len(out) - 1 :]
                self.kv[rid] += fed
                sampled.append(out)
                self._journal(rid, row, out)
                continue
            end = min(start + count, row.prefill)
            assert len(self.kv[rid]) == start, "a prefill has to continue where the KV cache ends"
            ids, _, update = MiniCPMO45OmniForConditionalGeneration.preprocess(
                self.model,
                torch.tensor(row.tokens[start:end]),
                req_id=rid,
                _omni_prompt_len=row.prompt_len,
                _omni_num_computed_tokens=start,
                duplex=row.duplex,
            )
            self.prefilled.append((rid, start, end))
            if "request_error" in update:
                errors[rid] = update["request_error"]
                sampled.append([])
                continue
            self.kv[rid] += ids.tolist()
            out = self._reply(row, 1) if end == row.prefill else []
            row.tokens += out
            sampled.append(out)
            self._journal(rid, row, out)
        result = OmniModelRunnerOutput(
            req_ids=req_ids, sampled_token_ids=sampled, logprobs=None, prompt_logprobs_dict={}, pooler_output=[]
        )
        if errors:
            result.request_errors = errors
        return result

    def _journal(self, rid: str, row, out: list[int]) -> None:
        state = self.helper.sessions[self.model._minicpmo45_duplex_request_sessions[rid]]
        for token in out:
            self.sampled.append((rid, row.seq, token))
            if row.seq in state.replay_samples:
                state.replay_samples[row.seq][1].append((token, None))
            state.pending_terminator_token = token


class Engine:
    """One Stage 0. ``lookahead`` steps are scheduled before the oldest one's output is read, as async scheduling does."""

    def __init__(
        self, tmp_path: Path, policy, *, scheduler_cls=OmniARScheduler, drafts: int = 0, blocks=None, **kwargs
    ):
        self.scheduler = make_engine_duplex_scheduler(
            tmp_path, max_model_len=kwargs.pop("max_model_len", 512), sliding_window=4096, scheduler_cls=scheduler_cls
        )
        self.scheduler.num_sampled_tokens_per_step = 1
        self.scheduler._window_policy = policy
        self.scheduler.max_num_scheduled_tokens = kwargs.pop("token_budget", 512)
        if drafts:
            self.scheduler.num_spec_tokens = self.scheduler.num_lookahead_tokens = drafts
        self.lookahead = 1 if scheduler_cls is OmniARScheduler else 2
        self.worker = Worker()
        self.in_flight: deque = deque()
        self.outputs: list = []
        self.steps = 0
        pool = self.scheduler.kv_cache_manager.block_pool
        self.total_blocks = pool.get_num_free_blocks()
        if blocks is not None:
            pool.get_new_blocks(self.total_blocks - blocks)
            self.total_blocks = blocks
        self.seq: dict[str, int] = {}

    def runtime_config(self) -> dict:
        return {
            "duplex_scheduler_token_id": 0,
            "duplex_first_append_context_tokens": len(CONTEXT),
            "duplex_window_prefix_tokens": len(CONTEXT),
            "duplex_window_special_token_ids": [LISTEN, SPEAK, TTS_BOS, CHUNK_EOS, CHUNK_TTS_EOS, TURN_EOS],
            "duplex_boundary_token_ids": {
                "listen_token_id": LISTEN,
                "chunk_eos_token_id": CHUNK_EOS,
                "chunk_tts_eos_token_id": CHUNK_TTS_EOS,
                "turn_eos_token_id": TURN_EOS,
                "unit_end_token_id": UNIT_END,
                "tts_bos_token_id": TTS_BOS,
            },
            "duplex_window_config": {
                "sliding_window_mode": "basic",
                "basic_window_high_tokens": HIGH,
                "basic_window_low_tokens": LOW,
            },
        }

    def append(self, session: str, text: list[int], reply=(LISTEN,), *, epoch: int = 0, config=None, **duplex) -> str:
        """Send one text unit; ``reply`` is what the model says to it."""
        rid = request_id(session, epoch)
        seq = self.seq[rid] = self.seq.get(rid, 0) + 1
        rows = len(CONTEXT) + 1 + len(text) if seq == 1 else 3 + len(text)
        self._send(rid, session, seq, rows, {"type": "text", "text_token_ids": text}, reply, config, duplex)
        return rid

    def interrupt(self, session: str, *, epoch: int = 0, rollback_after_seq: int | None = None, **duplex) -> str:
        rid = request_id(session, epoch)
        seq = self.seq[rid] = self.seq.get(rid, 0) + 1
        payload = {"type": "text", "force_listen": True, INTERRUPTION_KEY: True}
        if rollback_after_seq is not None:
            payload["rollback_after_seq"] = rollback_after_seq
        self._send(rid, session, seq, 4, payload, (LISTEN,), None, duplex)
        return rid

    def _send(self, rid, session, seq, rows, payload, reply, config, duplex) -> None:
        request = Request(
            request_id=rid,
            prompt_token_ids=[0] * rows,
            sampling_params=SamplingParams(
                max_tokens=20, temperature=0.0, stop_token_ids=[LISTEN, CHUNK_EOS, CHUNK_TTS_EOS]
            ),
            pooling_params=None,
            arrival_time=0.0,
            block_hasher=None,
            resumable=True,
        )
        runtime_config = self.runtime_config()
        runtime_config.update(config or {})
        request.model_intermediate_buffer = {
            "duplex": {
                "data_plane": True,
                "session_id": session,
                "epoch": 0,
                "seq": seq,
                "payload": payload,
                "runtime_config": runtime_config,
                "playback_rollback_floor_seq": max(0, seq - 5),
                "playback_rollback_idle_ranges": [],
                **duplex,
            }
        }
        self.worker.replies[rid, seq] = list(reply)
        self.scheduler.add_request(request)

    def step(self) -> bool:
        """Schedule one step, run it, and read outputs down to the lookahead. False when there is nothing to do."""
        output = self.scheduler.schedule()
        starts = {
            rid: self.scheduler.requests[rid].num_computed_tokens - count
            for rid, count in output.num_scheduled_tokens.items()
        }
        result = self.worker.execute(output, starts)
        self.in_flight.append((output, result))
        idle = not output.num_scheduled_tokens
        while self.in_flight and (idle or len(self.in_flight) >= self.lookahead):
            self.read()
        self.steps += 1
        return not idle

    def read(self) -> None:
        output, result = self.in_flight.popleft()
        for client in self.scheduler.update_from_output(output, result).values():
            self.outputs += client.outputs

    def run(self) -> None:
        for _ in range(500):
            if not self.step() and not self.in_flight and not self.unfinished():
                return
        raise AssertionError("the engine does not become idle")

    def unfinished(self) -> int:
        return self.scheduler.get_num_unfinished_requests()

    def say(self, session: str, text: list[int], reply=(LISTEN,), **kwargs) -> str:
        rid = self.append(session, text, reply, **kwargs)
        self.run()
        return rid

    def request(self, rid: str) -> Request:
        return self.scheduler.requests[rid]

    def attended(self, rid: str) -> list[int]:
        """The rows the next unit will attend to."""
        return self.worker.kv[rid][: self.request(rid).num_computed_tokens]

    def segments(self, rid: str) -> list[tuple[list[int], object]]:
        return [(list(o.new_token_ids), o.finish_reason) for o in self.outputs if o.request_id == rid]

    def blocks(self, rid: str) -> int:
        (manager,) = self.scheduler.kv_cache_manager.coordinator.single_type_managers
        return len(manager.req_to_blocks.get(rid, ()))

    def parked(self, rid: str) -> bool:
        return self.request(rid).status == RequestStatus.WAITING_FOR_STREAMING_REQ

    def free_blocks(self) -> int:
        return self.scheduler.kv_cache_manager.block_pool.get_num_free_blocks()

    def check_in_sync(self, rid: str, session: str) -> None:
        """Scheduler and worker agree on every unit, and the KV cache holds exactly those rows."""
        request, state = self.request(rid), self.worker.helper.sessions[session]
        units = getattr(request, "_minicpmo45_window_units", [])
        assert [unit["length"] for unit in units] == [len(unit.token_ids) for unit in state.window_units]
        rows = list(state.context_token_ids)
        for unit in state.window_units:
            rows += unit.token_ids
        start = getattr(request, "_minicpmo45_window_open_start", None)
        assert start is None or start == len(rows)
        rows += state.pending_window_unit.token_ids
        rows += request._all_token_ids[request.num_prompt_tokens : request.num_computed_tokens]
        if request.num_computed_tokens or not request.num_preemptions:
            assert self.attended(rid) == rows
            assert request.num_computed_tokens == request.num_tokens - 1
        assert request.num_prompt_tokens == len(request.prompt_token_ids)


def fed_rows(units: list[tuple[list[int], list[int]]], first: int) -> list[int]:
    """The rows of a session that keeps ``units[first:]``, from what was said: the last unit's terminator still waits."""
    rows = list(CONTEXT)
    for index, (text, reply) in enumerate(units):
        if index < first:
            continue
        rows += [UNIT, *text, *reply[:-1]]
        if index < len(units) - 1:
            rows += [reply[-1], UNIT_END]
    return rows
