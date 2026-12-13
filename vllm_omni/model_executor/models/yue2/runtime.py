# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Same-worker acoustic synthesis after releasing native AR slots."""

import copy
from dataclasses import dataclass, field
from enum import Enum, auto

import torch
from vllm import SamplingParams
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.engine import EngineCoreOutputs, FinishReason
from vllm.v1.request import RequestStatus, StreamingUpdate

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.omni_cfg_ar_scheduler import OmniCFGARScheduler
from vllm_omni.core.sched.output import OmniSchedulerOutput
from vllm_omni.engine import OmniEngineCoreOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.request import OmniRequest

from .batched_synthesis import BatchedSynthesisQueue
from .request import AUTO_ABC, SEMANTIC_ARGS
from .yue2 import (
    ABC_END,
    CODEC_OFFSET,
    CODEC_SIZE,
    CONTEXT,
    EOD,
    MUSIC_END,
    MUSIC_START,
    SEMANTIC_SAMPLING,
    STOP_TOKEN_IDS,
    Yue2Backbone,
    chunk_ranges,
    uses_scheduler_acoustic,
)


class AcousticPhase(Enum):
    TAIL_PENDING = auto()
    TAIL_IN_FLIGHT = auto()
    TAIL_READY = auto()
    HANDOFF_SUBMITTED = auto()
    SYNTHESIZING = auto()


_DETACHED_ACOUSTIC = (
    AcousticPhase.TAIL_READY,
    AcousticPhase.HANDOFF_SUBMITTED,
    AcousticPhase.SYNTHESIZING,
)


@dataclass
class Yue2SchedulerOutput(OmniSchedulerOutput):
    # Remove runner AR state without cancelling the model's acoustic job.
    acoustic_req_ids: set[str] = field(default_factory=set)
    replaced_req_ids: set[str] = field(default_factory=set)
    forced_tokens: dict[str, int] = field(default_factory=dict)
    semantic_phase_args: dict[str, dict] = field(default_factory=dict)
    acoustic_kv_bindings: dict[str, tuple[list[int], int, int]] = field(default_factory=dict)
    acoustic_tails: dict[str, tuple[list[int], bool]] = field(default_factory=dict)
    scheduled_end_positions: dict[str, int] = field(default_factory=dict)


@dataclass
class Yue2ModelRunnerOutput(OmniModelRunnerOutput):
    acoustic_started: list[str] = field(default_factory=list)
    acoustic_ready: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)
    acoustic_retired: set[str] = field(default_factory=set)


def _dspark_enabled(config):
    spec = config.speculative_config
    if spec is None:
        return False
    if (
        getattr(spec, "custom_method", None) != "yue2_dspark"
        or spec.num_speculative_tokens != 2
        or spec.draft_sample_method != "probabilistic"
        or not config.scheduler_config.async_scheduling
    ):
        raise ValueError(
            "YuE2 does not support speculative decoding outside async yue2_dspark K=2 probabilistic sampling"
        )
    return True


class Yue2ForCausalLM(Yue2Backbone, SupportsEagle3):
    # Request state is prepared outside replay; the captured AR forward only
    # returns hidden states. Acoustic work runs later on its own stream.
    mrv2_forward_returns_tensor = True
    emit_music_end_for_tail = True

    def __init__(self, *, vllm_config, prefix=""):
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("YuE2 requires TP=PP=1")
        _dspark_enabled(vllm_config)
        if vllm_config.cache_config.enable_prefix_caching or vllm_config.kv_transfer_config is not None:
            raise ValueError("YuE2 requires APC and external KV connectors disabled")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.acoustic_started: list[str] = []
        self.acoustic_retired: set[str] = set()
        config = vllm_config.model_config.hf_config
        sizes = [
            getattr(config, name, default)
            for name, default in (
                ("yue2_nar_batch_size", 1),
                ("yue2_vae_batch_size", 1),
                ("yue2_vae_tile_frames", 1024),
            )
        ]
        if any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in sizes):
            raise ValueError("YuE2 acoustic batch and tile sizes must be positive integers")
        batch_wait_ms = getattr(config, "yue2_nar_batch_wait_ms", 0)
        batch_max_tokens = getattr(config, "yue2_nar_batch_max_tokens", 0)
        if isinstance(batch_max_tokens, bool) or not isinstance(batch_max_tokens, int) or batch_max_tokens < 0:
            raise ValueError("YuE2 NAR batch token budget must be a nonnegative integer")
        self._synthesis = BatchedSynthesisQueue(
            self, *sizes, batch_wait_ms=batch_wait_ms, batch_max_tokens=batch_max_tokens
        )
        if isinstance(vllm_config.model_config.max_model_len, int):
            self._synthesis.context = min(self._synthesis.context, vllm_config.model_config.max_model_len)

    def create_mrv2_model_state(self, vllm_config, encoder_cache, device):
        from .model_state import Yue2ModelState

        return Yue2ModelState(vllm_config, self, encoder_cache, device)

    def on_requests_finished(self, finished_req_ids):
        views = [
            state.first_chunk_kv
            for rid in finished_req_ids
            if (state := self._states.get(rid)) is not None and state.first_chunk_kv is not None
        ]
        for request_id in finished_req_ids:
            if self._synthesis.cancel_request(request_id):
                self.acoustic_retired.add(request_id)
        super().on_requests_finished(finished_req_ids)
        for view in views:
            view.recycle_ready_event()

    def take_acoustic_retired(self) -> set[str]:
        retired, self.acoustic_retired = self.acoustic_retired, set()
        retired.update(self._synthesis.retired)
        self._synthesis.retired.clear()
        return retired

    def submit_acoustic(self, state, codec, truncated):
        if state.constants.skip_synthesis:
            return
        state.history = codec
        state.truncated = truncated
        state.finished = True
        self._synthesis.submit(state)
        self.acoustic_started.append(state.request_id)

    def _finish_request_safely(self, state, *, hit_end):
        self.submit_acoustic(state, state.history, state.truncated)

    def poll_audio(self, *, report_progress: bool = False):
        return self._synthesis.poll(report_progress=report_progress)

    def prepare_runner_inputs(self, **kwargs):
        result = super().prepare_runner_inputs(**kwargs)
        self._cfg_step = kwargs.get("sampling_extra_args") or []
        return result

    def sample(self, logits, sampling_metadata, *, device_history):
        if not any((args or {}).get("yue2_cfg_parent") is not None for args in self._cfg_step):
            return super().sample(logits, sampling_metadata, device_history=device_history)
        rows = {rid: i for i, (rid, _, _) in enumerate(self._step_rows)}
        pairs = []
        original_discard = self._step_discard
        discard = list(original_discard) if original_discard is not None else [False] * len(rows)
        for negative, args in enumerate(self._cfg_step):
            parent = (args or {}).get("yue2_cfg_parent")
            if parent is None:
                continue
            if parent not in rows:
                raise RuntimeError("YuE2 CFG branch scheduled without its parent")
            positive = rows[parent]
            if discard[positive] or discard[negative]:
                raise RuntimeError("YuE2 CFG requires complete paired prefills")
            # Only semantic columns are projected on semantic-only steps; the
            # unused -inf columns must not enter subtraction (-inf - -inf).
            lo, hi = MUSIC_END, CODEC_OFFSET + CODEC_SIZE
            cond, uncond = logits[positive, lo:hi], logits[negative, lo:hi]
            cond.copy_(uncond + args["yue2_cfg_scale"] * (cond - uncond))
            discard[negative] = True  # One RNG draw/history, on the positive row.
            pairs.append((positive, negative))
        self._step_discard = discard
        try:
            result = super().sample(logits, sampling_metadata, device_history=device_history)
        finally:
            self._step_discard = original_discard
        for positive, negative in pairs:
            result.sampled_token_ids[negative].copy_(result.sampled_token_ids[positive])
        return result


class Yue2SchedulerBase(OmniARScheduler):
    _dspark = False

    def __init__(self, *args, **kwargs):
        self._retiring_acoustic: dict[str, OmniRequest] = {}
        # Ordinary songs retain native admission, including one-slot deployments.
        OmniARScheduler.__init__(self, *args, **kwargs)

    @staticmethod
    def _settle_control_output(request, tokens: list[int], *, append: bool) -> None:
        # These rows bypass the generic stop handler but still fulfill the
        # async scheduler's output reservation for this step.
        if append:
            request.append_output_token_ids(tokens)
        if request.num_output_placeholders:
            request.num_output_placeholders -= len(tokens)
            assert request.num_output_placeholders >= 0

    def _free_request_blocks(self, request) -> None:
        if getattr(request, "yue2_retain_acoustic_kv", False):
            self._retiring_acoustic[request.request_id] = request
            return
        super()._free_request_blocks(request)

    def _release_acoustic_kv(self, request: OmniRequest) -> None:
        if getattr(request, "yue2_retain_acoustic_kv", False):
            request.yue2_retain_acoustic_kv = False
            self._free_request_blocks(request)

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        args = request.sampling_params.extra_args or {}
        if self._dspark and not is_stale:
            if args.get("yue2_skip_synthesis"):
                return super()._update_request_with_output(request, new_token_ids)
            if getattr(request, "yue2_acoustic_phase", None) is not None:
                # A lookahead verification can already be queued when EOS arrives.
                # Its forward writes the EOS KV, but none of its draws are audio.
                self._settle_control_output(request, new_token_ids, append=False)
                return [], False
            if MUSIC_END in new_token_ids:
                return self._finish_verified_song(request, new_token_ids)
        if not is_stale and args.get(AUTO_ABC):
            bridge = getattr(request, "yue2_abc_bridge", None)
            if bridge is not None:
                if new_token_ids != [bridge]:
                    raise RuntimeError(f"YuE2 ABC bridge must emit {bridge}")
                self._settle_control_output(request, new_token_ids, append=True)
                if bridge == ABC_END:
                    request.yue2_abc_bridge = MUSIC_START
                else:
                    request.yue2_abc_bridge = None
                    request.sampling_params.extra_args = request.yue2_semantic_phase_args
                return [], False
            self._settle_control_output(request, new_token_ids, append=True)
            tokens = list(request.output_token_ids)
            if ABC_END in tokens or len(tokens) >= request.max_tokens:
                hit_end = bool(tokens and tokens[-1] == ABC_END)
                abc = tokens[:-1] if hit_end else tokens
                if not abc or any(not 0 <= token < EOD for token in abc):
                    request.status = RequestStatus.FINISHED_ERROR
                    request.stop_reason = "YuE2 generated an empty or invalid ABC score"
                    return [], True
                request.yue2_abc_ids = abc
                request.yue2_abc_truncated = not hit_end
                prefix = list(request.prompt_token_ids) + abc + [ABC_END, MUSIC_START]
                semantic_args = args[SEMANTIC_ARGS]
                if semantic_args.get("yue2_cfg_scale", 1) == 1:
                    # Keep the existing prompt, positions, and KV allocation.
                    # The next forward consumes ABC_END and emits MUSIC_START.
                    request.yue2_abc_bridge = MUSIC_START if hit_end else ABC_END
                    request.yue2_semantic_phase_args = {**semantic_args, "yue2_prefix_ids": prefix}
                    if "omni_user_seed" in args:
                        request.yue2_semantic_phase_args["omni_user_seed"] = args["omni_user_seed"]
                    request.max_tokens = len(abc) + 2 + semantic_args["yue2_max_audio_frames"] + 2
                else:
                    request.yue2_next_prefix = prefix
            # ABC tokens are an internal phase; no client-visible completion.
            return [], False
        if not is_stale and new_token_ids == [MUSIC_END] and args.get("yue2_skip_synthesis", False):
            if (parent_id := args.get("yue2_cfg_parent")) is not None:
                parent = self.requests.get(parent_id)
                if (
                    parent is not None
                    and getattr(parent, "yue2_acoustic_phase", None) is not AcousticPhase.SYNTHESIZING
                ):
                    # Both branches must consume EOS on the parent's synthesis handoff step.
                    self._settle_control_output(
                        request, new_token_ids, append=request.output_token_ids[-1:] != [MUSIC_END]
                    )
                    return [], False
            return super()._update_request_with_output(request, new_token_ids, is_stale=is_stale)
        phase = getattr(request, "yue2_acoustic_phase", None)
        if phase in _DETACHED_ACOUSTIC and not is_stale:
            assert new_token_ids == [MUSIC_END]
            # Keep the end token for the final audio output, not this AR handoff.
            self._settle_control_output(request, new_token_ids, append=False)
            return [], False
        if not is_stale and new_token_ids == [MUSIC_END]:
            if uses_scheduler_acoustic(args) and request.num_tokens == len(args["yue2_prefix_ids"]):
                self._settle_control_output(request, new_token_ids, append=True)
                request.status = RequestStatus.FINISHED_ERROR
                request.stop_reason = "YuE2 generated an empty semantic sequence"
                return [], True
            if phase is not None:
                self._settle_control_output(request, new_token_ids, append=False)
                return [], False
            # The sampled EOS still needs its own forward to write its KV.
            # Keep the request running for the tail instead of applying the
            # generic scheduler's EOS stop and immediately releasing its pages.
            self._settle_control_output(request, new_token_ids, append=True)
            request.yue2_acoustic_phase = AcousticPhase.TAIL_PENDING
            request.yue2_semantic_truncated = getattr(request, "yue2_force_music_end", False)
            request.yue2_force_music_end = False
            if (
                uses_scheduler_acoustic(args)
                and request.num_computed_tokens >= request.num_tokens
                and request.num_in_flight_tokens > 0
            ):
                self._park_eos_tail(request)
            return [], False
        prefix = len(args.get("yue2_prefix_ids", ()))
        budget = args.get("yue2_max_audio_frames")
        if (
            not is_stale
            and prefix
            and budget is not None
            and args.get("yue2_phase", "semantic") == "semantic"
            and args.get("yue2_cfg_scale", 1) == 1
            and args.get("yue2_cfg_parent") is None
            and request.num_tokens + len(new_token_ids) - prefix == budget
            and new_token_ids
            and all(CODEC_OFFSET <= token < CODEC_OFFSET + CODEC_SIZE for token in new_token_ids)
        ):
            request.yue2_force_music_end = True
        return super()._update_request_with_output(request, new_token_ids, is_stale=is_stale)

    def _finish_verified_song(self, request, tokens):
        """Retain the verified codec prefix. Publish EOS only with the final audio."""
        end = tokens.index(MUSIC_END)
        codec = tokens[:end]
        self._settle_control_output(request, tokens, append=False)
        request.append_output_token_ids(tokens[: end + 1])
        frames = request.num_output_tokens - 1
        if not frames:
            request.status = RequestStatus.FINISHED_ERROR
            request.stop_reason = "YuE2 generated an empty semantic sequence"
            return [], True
        request.yue2_semantic_truncated = frames >= request.sampling_params.extra_args["yue2_max_audio_frames"]
        request.spec_token_ids = []
        if request.num_in_flight_tokens:
            self._park_eos_tail(request)
        elif end < len(tokens) - 1:
            # Accepted draft EOS was an input of this verification, so its KV exists.
            self._park_eos_tail(request)
            request.yue2_acoustic_phase = AcousticPhase.TAIL_READY
        else:
            # A bonus/replacement EOS still needs the ordinary one-token tail.
            request.yue2_acoustic_phase = AcousticPhase.TAIL_PENDING
        return codec, False

    def _park_eos_tail(self, request) -> None:
        if request in self.running:
            self.running.remove(request)
        request.yue2_acoustic_phase = AcousticPhase.TAIL_IN_FLIGHT

    def get_num_unfinished_requests(self):
        return (
            super().get_num_unfinished_requests()
            + len(self._retiring_acoustic)
            + sum(
                getattr(r, "yue2_acoustic_phase", None) not in (None, AcousticPhase.TAIL_PENDING)
                and not r.is_finished()
                for r in self.requests.values()
            )
        )

    def schedule(self, throttle_prefills=False):
        if isinstance(self, OmniCFGARScheduler) and self._pairs:
            output = OmniCFGARScheduler.schedule(self, throttle_prefills)
        else:
            output = OmniARScheduler.schedule(self, throttle_prefills)
        acoustic = set()
        replaced = set()
        forced = {}
        semantic = {}
        bindings = {}
        tails = {}
        ends = {}
        for rid, request in self.requests.items():
            phase = getattr(request, "yue2_acoustic_phase", None)
            if phase in _DETACHED_ACOUSTIC:
                acoustic.add(rid)
            # A queued semantic pair no longer owns its old ABC slot. Release
            # it before the runner admits any new rows on this step.
            if getattr(request, "yue2_reset_phase", False):
                replaced.add(rid)
                request.yue2_reset_phase = False
            if rid in output.num_scheduled_tokens:
                ends[rid] = request.num_computed_tokens
                phase_args = getattr(request, "yue2_semantic_phase_args", None)
                if phase_args and ends[rid] >= len(phase_args["yue2_prefix_ids"]):
                    semantic[rid] = phase_args
                elif (bridge := getattr(request, "yue2_abc_bridge", None)) is not None and ends[
                    rid
                ] <= request.num_tokens:
                    forced[rid] = bridge
                if getattr(request, "yue2_force_music_end", False) and ends[rid] <= request.num_tokens:
                    # Consume the last valid codec token before emitting EOS.
                    # Skipping sampling on this row also defers synthesis until
                    # the next forward writes the actual EOS KV.
                    forced[rid] = MUSIC_END
            completed_tail = phase is AcousticPhase.TAIL_READY
            if completed_tail or rid in ends:
                if phase in (AcousticPhase.TAIL_PENDING, AcousticPhase.TAIL_IN_FLIGHT, AcousticPhase.TAIL_READY):
                    args = request.sampling_params.extra_args or {}
                    prefix = len(args.get("yue2_prefix_ids", ()))
                    length = request.num_tokens
                    frames = length - prefix - 1
                    cache = self.kv_cache_manager
                    if (
                        prefix > 0
                        and frames > 0
                        and uses_scheduler_acoustic(args)
                        and (completed_tail or ends[rid] == length)
                    ):
                        codec = list(request.output_token_ids[-frames - 1 : -1])
                        tails[rid] = (codec, getattr(request, "yue2_semantic_truncated", False))
                        if completed_tail:
                            request.yue2_acoustic_phase = AcousticPhase.HANDOFF_SUBMITTED
                        else:
                            forced[rid] = MUSIC_END
                            self._park_eos_tail(request)
                    if rid in tails and (completed_tail or output.num_scheduled_tokens[rid] == 1):
                        context = min(self.max_model_len, CONTEXT)
                        if context - prefix < 5:
                            continue
                        if len(chunk_ranges(frames, prefix, context)) != 1:
                            continue
                        expected = list(args["yue2_prefix_ids"]) + codec + [MUSIC_END]
                        if list(request.all_token_ids) != expected:
                            continue
                        (blocks,) = cache.get_block_ids(rid)
                        required = length + frames + 2
                        if len(blocks) * self.block_size < required:
                            if cache.allocate_slots(request, 1, num_lookahead_tokens=frames + 1) is None:
                                continue
                            (blocks,) = cache.get_block_ids(rid)
                        bindings[rid] = (blocks, length, frames)
                        # The worker can begin reading before EngineCore
                        # consumes this step. Protect the allocation now,
                        # including an abort that arrives before its ACK.
                        request.yue2_retain_acoustic_kv = True
        return Yue2SchedulerOutput(
            **vars(output),
            acoustic_req_ids=acoustic,
            replaced_req_ids=replaced,
            forced_tokens=forced,
            semantic_phase_args=semantic,
            acoustic_kv_bindings=bindings,
            acoustic_tails=tails,
            scheduled_end_positions=ends,
        )

    def update_from_output(self, scheduler_output, model_runner_output):
        # An audio result can race with an abort. Either completion signal
        # proves that the synthesis stream is done reading these pages.
        for rid in getattr(model_runner_output, "acoustic_retired", set()) | set(
            getattr(model_runner_output, "acoustic_ready", {})
        ):
            if retired := self._retiring_acoustic.pop(rid, None):
                self._release_acoustic_kv(retired)
        started = getattr(model_runner_output, "acoustic_started", ())
        for rid in started:
            request = self.requests.get(rid)
            if request is not None and not request.is_finished():
                request.yue2_acoustic_phase = AcousticPhase.SYNTHESIZING
                request.yue2_retain_acoustic_kv = getattr(request, "yue2_retain_acoustic_kv", False) or rid in getattr(
                    scheduler_output, "acoustic_kv_bindings", {}
                )
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        completed_rows = set(getattr(model_runner_output, "req_ids", ()))
        for rid, end in getattr(scheduler_output, "scheduled_end_positions", {}).items():
            request = self.requests.get(rid)
            phase = getattr(request, "yue2_acoustic_phase", None)
            if (
                request is not None
                and rid in completed_rows
                and not request.is_finished()
                and (request in self.running or phase is AcousticPhase.TAIL_IN_FLIGHT)
                and phase in (AcousticPhase.TAIL_PENDING, AcousticPhase.TAIL_IN_FLIGHT)
                and request.num_computed_tokens >= request.num_tokens
                # The scheduled end includes speculative inputs that rejection
                # rolled back. Wait for the EOS forward, not its optimistic end.
                and (
                    (not self._dspark and end == request.num_tokens)
                    or (self._dspark and phase is AcousticPhase.TAIL_IN_FLIGHT and request.num_in_flight_tokens == 0)
                )
                and uses_scheduler_acoustic(request.sampling_params.extra_args or {})
            ):
                # This step was submitted before the preceding step's EOS
                # reached the scheduler. Its forward already wrote the tail.
                request.yue2_acoustic_phase = AcousticPhase.TAIL_READY
                if request in self.running:
                    self.running.remove(request)
        for rid in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(rid)
            prefix = getattr(request, "yue2_next_prefix", None)
            if request is None or request.is_finished() or prefix is None:
                continue
            old_params = request.sampling_params
            args = dict(old_params.extra_args[SEMANTIC_ARGS])
            args["yue2_prefix_ids"] = prefix
            # Carry the client-facing sampling state across the ABC -> semantic
            # transition: the rebuilt params keep the request seed (request-local
            # randomness) and, with it, the explicit seeded-isolation opt-in, so
            # an isolated request does not rejoin the batch for its semantic
            # phase. The model-local ``yue2_seed`` is separate and untouched.
            client_seed = old_params.seed
            if client_seed is not None:
                args["tts_local_seed"] = client_seed
                if old_params.extra_args.get("omni_user_seed"):
                    args["omni_user_seed"] = True
            params = SamplingParams(
                max_tokens=args["yue2_max_audio_frames"] + 2,
                detokenize=False,
                stop_token_ids=list(STOP_TOKEN_IDS),
                extra_args=args,
                seed=client_seed,
            )
            self.running.remove(request)
            self._release_replaced_streaming_prompt_cache(request)
            update = StreamingUpdate(
                mm_features=None,
                prompt_token_ids=prefix,
                max_tokens=params.max_tokens,
                arrival_time=request.arrival_time,
                sampling_params=params,
            )
            update.additional_information = request.additional_information
            self._replace_streaming_session(request, update)
            request.max_tokens = params.max_tokens
            request.yue2_next_prefix = None
            request.yue2_reset_phase = True
            self.waiting.prepend_request(request)
        for rid in started:
            request = self.requests.get(rid)
            if request is None or request.is_finished():
                continue
            if request in self.running:
                self.running.remove(request)
            self._inflight_prefills.discard(request)
            if not request.yue2_retain_acoustic_kv:
                self._free_request_blocks(request)
            self.encoder_cache_manager.free(request)
        for rid in getattr(model_runner_output, "acoustic_retired", ()):
            request = self.requests.get(rid)
            if request is not None:
                self._release_acoustic_kv(request)
        for rid, payload in getattr(model_runner_output, "acoustic_ready", {}).items():
            request = self.requests.get(rid)
            if request is None or request.is_finished():
                continue  # Abort won the race; normal finished-ID cleanup cancels the job.
            failed = bool(payload["meta.error"])
            if hasattr(request, "yue2_abc_ids"):
                payload["abc_token_ids"] = torch.tensor(request.yue2_abc_ids, dtype=torch.int64)
                payload["meta.abc_truncated"] = torch.tensor(request.yue2_abc_truncated)
            if not request.output_token_ids or request.output_token_ids[-1] != MUSIC_END:
                request.append_output_token_ids(MUSIC_END)
            request.status = RequestStatus.FINISHED_ERROR if failed else RequestStatus.FINISHED_STOPPED
            request.yue2_retain_acoustic_kv = False
            self._free_request(request)
            batch = outputs.setdefault(request.client_index, EngineCoreOutputs())
            # Audio completes after the parent scheduler's coalesced-output flush.
            held_tokens = self._held_token_ids.pop(rid, [])
            batch.outputs.append(
                OmniEngineCoreOutput(
                    request_id=rid,
                    new_token_ids=held_tokens + [MUSIC_END],
                    is_coalesced=bool(held_tokens),
                    finish_reason=FinishReason.ERROR if failed else FinishReason.STOP,
                    stop_reason="YuE2 synthesis failed" if failed else MUSIC_END,
                    multimodal_output=payload,
                )
            )
        # Merge, since the base scheduler may already have emitted abort IDs.
        for client, finished in (self.finished_req_ids_dict or {}).items():
            batch = outputs.setdefault(client, EngineCoreOutputs())
            batch.finished_requests = (batch.finished_requests or set()) | finished
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict.clear()
        return outputs


class Yue2Scheduler(Yue2SchedulerBase, OmniCFGARScheduler):
    """Reuse native atomic admission; expose only the parent outside stage 0."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.policy != SchedulingPolicy.FCFS or self.cache_config.enable_prefix_caching:
            raise ValueError("YuE2 requires FCFS and disabled prefix caching")
        self._dspark = _dspark_enabled(self.vllm_config)
        if self.connector is not None:
            raise ValueError("YuE2 does not support KV connectors")
        if len(self.kv_cache_manager.kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("YuE2 requires one full-attention KV group")
        self._capacity = self.kv_cache_manager.block_pool.num_gpu_blocks - 1 - self.kv_cache_manager.watermark_blocks
        self._pairs = {}
        self._request_pairs = {}
        self._prefill_min_output_tokens = 0
        self._internal_ids: set[str] = set()
        self._rejected: dict[str, str] = {}

    def _update_after_schedule(self, scheduler_output) -> None:
        super()._update_after_schedule(scheduler_output)
        if self.scheduler_config.async_scheduling:
            # PP=1. Upstream rolls back rejected drafts before settling the
            # remaining placeholders in _update_request_with_output.
            for rid in scheduler_output.num_scheduled_tokens:
                request = self.requests[rid]
                if not request.is_prefill_chunk:
                    request.num_output_placeholders += 1
                    if self._dspark:
                        request.num_output_placeholders += len(
                            scheduler_output.scheduled_spec_decode_tokens.get(rid, ())
                        )
                        request.num_output_placeholder_steps += 1
                        request.spec_token_ids = [-1] * scheduler_output.num_spec_tokens_to_schedule

    def get_num_unfinished_requests(self):
        return super().get_num_unfinished_requests() + len(self._rejected)

    def schedule(self, throttle_prefills=False):
        self.waiting.remove_requests([self.requests[rid] for rid in self._rejected if rid in self.requests])
        return super().schedule(throttle_prefills)

    def add_request(self, request):
        super().add_request(request)
        if getattr(getattr(self, "scheduler_config", None), "async_scheduling", False):
            args = request.sampling_params.extra_args or {}
            if self._dspark and (
                args.get("yue2_phase") != "semantic"
                or args.get(AUTO_ABC)
                or args.get("yue2_cfg_scale", 1) != 1
                or any(
                    args.get(f"yue2_{key}", value) != value
                    for key, value in SEMANTIC_SAMPLING.items()
                    if key != "max_tokens"
                )
            ):
                self._rejected[request.request_id] = (
                    "YuE2 DSpark requires cot=off, cfg_scale=1 and the semantic sampling preset"
                )
                return
            semantic = args.get(SEMANTIC_ARGS, args)
            skip_synthesis = bool(semantic.get("yue2_skip_synthesis", False))
            if not skip_synthesis and (
                not uses_scheduler_acoustic(args)
                or not uses_scheduler_acoustic({**semantic, "yue2_prefix_ids": request.prompt_token_ids})
            ):
                self._rejected[request.request_id] = (
                    "YuE2 async scheduling requires cfg_scale=1 "
                    "with explicit phase inputs; disable async_scheduling for the legacy path"
                )
                return
        self._add_negative(request)

    def _add_negative(self, request):
        args = request.sampling_params.extra_args or {}
        if (
            args.get("yue2_phase") != "semantic"
            or args.get("yue2_cfg_scale", 1) == 1
            or args.get("yue2_cfg_parent") is not None
            or getattr(request, "yue2_cfg_created", False)
        ):
            return
        prefix = list(args["yue2_negative_prefix"])
        if args.get("yue2_cfg_needs_abc"):
            prefix += request.yue2_abc_ids + [ABC_END, MUSIC_START]
        lengths = (request.num_prompt_tokens, len(prefix))
        pages = sum(-(-min(self.max_model_len, n + request.max_tokens) // self.block_size) for n in lengths)
        if (
            min(self.max_num_running_reqs, self.max_num_active_reqs) < 2
            or self.scheduler_config.enable_chunked_prefill
            or sum(lengths) > self.max_num_scheduled_tokens
            or pages > self._capacity
        ):
            self._rejected[request.request_id] = (
                "YuE2 CFG requires complete prefills and sufficient AR slots, prefill token budget and KV capacity; "
                "disable chunked prefill, increase deployment capacity or reduce the request budget"
            )
            return
        # Branch-local sampling state must not mutate the parent's nested args.
        params = copy.deepcopy(request.sampling_params)
        child_id = request.request_id + "-yue2-negative"
        params.extra_args.update(
            yue2_prefix_ids=prefix,
            yue2_cfg_parent=request.request_id,
            yue2_skip_synthesis=True,
        )
        negative = OmniRequest(
            child_id,
            prefix,
            params,
            None,
            external_req_id=child_id,
            client_index=request.client_index,
            arrival_time=request.arrival_time,
            priority=request.priority,
        )
        self._internal_ids.add(child_id)
        request.yue2_cfg_created = True
        self._pairs[request.request_id] = {"cond": request.request_id, "uncond": child_id}
        self._request_pairs.update({request.request_id: request.request_id, child_id: request.request_id})
        OmniARScheduler.add_request(self, negative)

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        # EngineCore uses this return value to send shutdown/abort outputs.
        return [request for request in finished if request.request_id not in self._internal_ids]

    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        # Automatic ABC may have replaced a prompt during this update.
        for rid in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(rid)
            if request is not None and not request.is_finished():
                self._add_negative(request)
        for rid, reason in self._rejected.items():
            request = self.requests.get(rid)
            if request is None or request.is_finished():
                continue
            self.finish_requests(rid, RequestStatus.FINISHED_ERROR)
            batch = outputs.setdefault(request.client_index, EngineCoreOutputs())
            batch.outputs.append(
                OmniEngineCoreOutput(
                    request_id=rid,
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    stop_reason=reason,
                )
            )
            batch.finished_requests = (batch.finished_requests or set()) | {rid}
        self._rejected.clear()
        for batch in outputs.values():
            batch.outputs = [output for output in batch.outputs if output.request_id not in self._internal_ids]
            if batch.finished_requests is not None:
                batch.finished_requests.difference_update(self._internal_ids)
        # Keep scheduler.finished_req_ids intact: the worker needs them to
        # release negative-row model/runner state, even though clients do not.
        self._internal_ids.intersection_update(self.requests)
        return outputs
