# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observe first-prefill admissions in a dedicated single-session benchmark server."""

import json
import os
import time
from pathlib import Path

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefix import static_context

from . import POLICY


class MeasuredScheduler(OmniARScheduler):
    """Use normal sync scheduling. The driver submits exactly one trial at a time."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._folder = Path(os.environ["DUPLEX_BENCH_DIR"])
        self._pending_trial = None
        self._prefix_history = []

    def add_request(self, request):
        self._track(request)
        super().add_request(request)

    def schedule(self, throttle_prefills=False):
        step = super().schedule(throttle_prefills)
        self._measure(step)
        return step

    def update_from_output(self, scheduler_output, model_runner_output):
        pending = self._pending_trial
        if not pending or pending[0] not in scheduler_output.num_scheduled_tokens:
            return super().update_from_output(scheduler_output, model_runner_output)
        rid = pending[0]
        req = self.requests.get(rid)
        failed = (
            req is None
            or req.is_finished()
            or req.num_stale_output_tokens > 0
            or rid not in model_runner_output.req_ids
            or rid in (getattr(model_runner_output, "request_errors", None) or {})
            or rid in getattr(model_runner_output, "invalid_logits_req_ids", ())
        )
        result = super().update_from_output(scheduler_output, model_runner_output)
        self._complete(rid, scheduler_output.num_scheduled_tokens[rid], failed)
        return result

    def _track(self, req):
        if req.request_id in self.requests:
            return
        env = (getattr(req, "model_intermediate_buffer", None) or {}).get("duplex") or {}
        if env.get("seq") != 1:
            return
        path = self._folder / "trial.json"
        if not path.is_file():
            return
        trial = json.loads(path.read_text())
        if Path(trial["id"]).name != trial["id"]:
            raise ValueError("Invalid benchmark trial ID")
        if trial["session"] != env.get("session_id"):
            return
        if trial["case"] == "salt":
            req.cache_salt = "bench-salt-" + trial["id"]
        enabled = bool(self.cache_config.enable_prefix_caching)
        policy = self._prefix_policy
        cls = type(policy)
        resolved = f"{cls.__module__}.{cls.__qualname__}" if policy is not None else None
        declared = getattr(self.vllm_config.model_config, "scheduler_prefix_policy", None)
        reset = trial["case"] in ("cold", "reset")
        ok = bool(self.reset_prefix_cache()) if enabled and reset else None
        if ok or not enabled:
            self._prefix_history.clear()
        self._pending_trial = (
            req.request_id,
            dict(
                trial,
                reset_ok=ok,
                enabled=enabled,
                policy=resolved,
                declared_policy=declared,
                active=resolved == declared == POLICY,
                tp=self.vllm_config.parallel_config.tensor_parallel_size,
                salt_injected=trial["case"] == "salt",
            ),
        )

    def _measure(self, output):
        pending = self._pending_trial
        if not pending:
            return
        rid, row = pending
        n = output.num_scheduled_tokens.get(rid, 0)
        if not n or "start" in row:
            return
        item = next((i for i in output.scheduled_new_reqs if i.req_id == rid), None)
        if item is None:
            raise RuntimeError("Expected a fresh Stage 0 request")
        req = self.requests[rid]
        ctx = static_context(item.model_intermediate_buffer, req.num_prompt_tokens)
        hit = getattr(item, "local_duplex_hit", None)
        if item.num_computed_tokens or hit is not None:
            if not (
                row["active"]
                and ctx
                and hit
                and hit.matches(item)
                and hit.session_id == ctx.session_id == row["session"]
                and hit.epoch == ctx.epoch
                and hit.context_digest == ctx.digest
                and hit.block_size == self.block_size
                and hit.num_tokens <= ctx.length
            ):
                raise RuntimeError("Missing or stale Stage 0 prefix proof")
        row.update(
            prompt=req.num_prompt_tokens,
            static=ctx.length if ctx else None,
            reused=item.num_computed_tokens,
            proof=hit.num_tokens if hit else 0,
            chunks=0,
            computed=0,
            block=self.block_size,
            common=0,
        )
        if ctx:
            audio_len = ctx.length - len(ctx.before) - len(ctx.after)
            tokens = (*ctx.before, *((ctx.audio_id,) * audio_len), *ctx.after)
            history = self._prefix_history
            for salt, other in history:
                if salt == req.cache_salt:
                    overlap = next(
                        (i for i, (a, b) in enumerate(zip(other, tokens)) if a != b),
                        min(len(tokens), len(other)),
                    )
                    row["common"] = max(row["common"], overlap)
            history.append((req.cache_salt, tokens))
            row["digest"] = ctx.digest.hex()
            row["audio"] = ctx.audio_id
            row["audio_tokens"] = audio_len
        row["start"] = time.monotonic_ns()

    def _complete(self, request_id, width, failed):
        pending = self._pending_trial
        if not pending:
            return
        rid, row = pending
        if rid != request_id or "start" not in row:
            return
        if failed:
            self._pending_trial = None
            return
        row["computed"] += width
        row["chunks"] += 1
        if row["computed"] + row["reused"] < row["prompt"]:
            return
        row["prefill_ms"] = (time.monotonic_ns() - row.pop("start")) / 1e6
        path = self._folder / (row["id"] + ".json")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(row))
        temp.replace(path)
        self._pending_trial = None
