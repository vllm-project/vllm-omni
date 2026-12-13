# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind YuE2's request-owned sampler to Model Runner V2 batches."""

import time
from dataclasses import dataclass, fields
from typing import Any

import torch
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState, RequestLifecycleUpdate
from vllm_omni.worker_v2.omni_sampler import OmniSampler, OmniSamplingOutput, StandardSample
from vllm_omni.worker_v2.warmup import is_warmup_request

from .runtime import Yue2ModelRunnerOutput, Yue2SchedulerOutput
from .yue2 import KEY_MAX_AUDIO_FRAMES, SEMANTIC_SAMPLING, PagedAcousticKV, _flash_attention_fn, chunk_ranges


@dataclass
class _AcousticOutput:
    started: list[str]
    ready: dict[str, dict[str, torch.Tensor]]
    retired: set[str]

    def attach(self, output: ModelRunnerOutput) -> Yue2ModelRunnerOutput:
        # V2's transient attributes are not dataclass constructor arguments.
        return Yue2ModelRunnerOutput(
            **{item.name: getattr(output, item.name) for item in fields(output)},
            acoustic_started=self.started,
            acoustic_ready=self.ready,
            acoustic_retired=self.retired,
        )


class _AsyncYue2Output(AsyncModelRunnerOutput):
    def __init__(self, output: AsyncModelRunnerOutput, acoustic: _AcousticOutput, commit_draws):
        self.output = output
        self.acoustic = acoustic
        self.commit_draws = commit_draws

    def get_output(self) -> Yue2ModelRunnerOutput:
        output = self.output.get_output()
        self.commit_draws(output)
        return self.acoustic.attach(output)

    def get_kv_connector_output(self):
        return self.output.get_kv_connector_output()


class Yue2ModelState(OmniModelState):
    _forced_tokens: dict[str, int] | None = None
    _semantic_phase_args: dict[str, dict] | None = None
    _forced_rows: tuple[tuple[int, int], ...] = ()
    _kv_pool: dict[str, torch.Tensor] | None = None
    _paged_layers: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    _kv_ready_events: list[torch.cuda.Event] | None = None

    def after_execute_model(self, output: SchedulerOutput, caches: dict[str, torch.Tensor]) -> None:
        """Bind pages after AR writes and submit completed semantic sequences for synthesis."""
        if not isinstance(output, Yue2SchedulerOutput):
            return
        self._bind_paged_acoustic_kv(output, caches)
        for rid, (codec, truncated) in output.acoustic_tails.items():
            state = self.model._states.get(rid)
            if rid in output.acoustic_kv_bindings and (state is None or state.first_chunk_kv is None):
                self.model.acoustic_retired.add(rid)
            if state is None or state.finished:
                continue
            self.model.submit_acoustic(state, codec, truncated)

    def _bind_paged_acoustic_kv(self, output: SchedulerOutput, caches: dict[str, torch.Tensor]) -> None:
        if not isinstance(output, Yue2SchedulerOutput) or not output.acoustic_kv_bindings or not caches:
            return
        if not next(iter(caches.values())).is_cuda:
            return
        try:
            from vllm.vllm_flash_attn import flash_attn_interface, flash_attn_varlen_func
        except ImportError:
            return

        version = 3 if _flash_attention_fn() is not None else 2
        if not flash_attn_interface.is_fa_version_supported(version):
            return
        model = self.model
        if self._kv_pool is not caches:
            layers = []
            for layer in model.model.layers:
                attn = layer.self_attn
                cache = caches.get(attn.attn.layer_name)
                if cache is None or cache.dtype != model.vae2llm.weight.dtype:
                    return
                if cache.ndim == 4 and cache.shape[-1] == 2 * attn.head_dim:
                    keys, values = cache.transpose(1, 2).split(attn.head_dim, dim=-1)
                elif cache.ndim == 5 and cache.shape[0] == 2 and cache.shape[-1] == attn.head_dim:
                    keys, values = cache.unbind(0)
                else:
                    return
                layers.append((keys, values))
            self._kv_pool, self._paged_layers = caches, layers
        assert self._paged_layers is not None
        if self._kv_ready_events is None:
            self._kv_ready_events = []
        for rid, (blocks, length, frames) in output.acoustic_kv_bindings.items():
            state = model._states.get(rid)
            if state is None or state.first_chunk_kv is not None or state.prompt_len + frames + 1 != length:
                continue
            if len(chunk_ranges(frames, state.prompt_len, model._synthesis.context)) != 1:
                continue
            block_size = self._paged_layers[0][0].shape[1]
            if len(blocks) * block_size < length + frames + 2:
                continue
            view = PagedAcousticKV.bind(self._paged_layers, blocks, length, frames, flash_attn_varlen_func, version)
            ready = self._kv_ready_events.pop() if self._kv_ready_events else torch.cuda.Event()
            # Fence the KV writes and the metadata uploads before synthesis.
            ready.record(torch.cuda.current_stream(view.block_table.device))
            view.ready_event = ready
            view.ready_event_pool = self._kv_ready_events
            state.first_chunk_kv = view

    def get_request_lifecycle(self, scheduler_output: SchedulerOutput) -> RequestLifecycleUpdate | None:
        if not isinstance(scheduler_output, Yue2SchedulerOutput):
            return None
        self._forced_tokens = scheduler_output.forced_tokens
        self._semantic_phase_args = scheduler_output.semantic_phase_args
        return RequestLifecycleUpdate(
            reset_req_ids=scheduler_output.replaced_req_ids,
            release_req_ids=scheduler_output.acoustic_req_ids,
        )

    def finalize_runner_output(
        self, output: ModelRunnerOutput | AsyncModelRunnerOutput, *, idle: bool
    ) -> Yue2ModelRunnerOutput | AsyncModelRunnerOutput:
        ready, submitted = self.model.poll_audio(report_progress=True)
        acoustic = _AcousticOutput(
            started=list(self.model.acoustic_started),
            ready=ready,
            retired=self.model.take_acoustic_retired(),
        )
        self.model.acoustic_started.clear()
        if idle and not acoustic.ready and not acoustic.retired and not submitted:
            # This callback runs on the worker thread, outside the API event
            # loop. Retain the acoustic poll cadence without busy-spinning.
            time.sleep(0.001)
        draws = {} if idle else self.model.take_legacy_draws()

        def commit_draws(materialized):
            if draws:
                self.model.commit_legacy_draws(draws, materialized)
                draws.clear()

        if isinstance(output, AsyncModelRunnerOutput):
            return _AsyncYue2Output(output, acoustic, commit_draws)
        commit_draws(output)
        return acoustic.attach(output)

    def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        self._forced_rows = ()
        if all(is_warmup_request(rid) for rid in input_batch.req_ids):
            return inputs
        # Profiling/capture uses InputBatch.make_dummy with random IDs and no
        # admitted requests. Its slot numbers may overlap live buffers.
        if not any(rid in req_states.req_id_to_index for rid in input_batch.req_ids):
            return inputs
        # The parent supplies buffers in forward order, including both CFG rows.
        buffers = inputs["model_intermediate_buffer"]
        phase_args = self._semantic_phase_args or {}
        discard = ~self._sample_keep_mask(input_batch)
        forced_tokens = self._forced_tokens or {}
        self._forced_rows = tuple(
            (i, forced_tokens[rid])
            for i, rid in enumerate(input_batch.req_ids)
            if rid in forced_tokens and not discard[i]
        )
        for i, _ in self._forced_rows:
            discard[i] = True
        self.model.prepare_runner_inputs(
            req_ids=input_batch.req_ids,
            num_computed_tokens=input_batch.num_computed_tokens_np,
            num_scheduled_tokens=input_batch.num_scheduled_tokens,
            input_ids=input_batch.input_ids,
            positions=input_batch.positions,
            sampling_extra_args=[
                phase_args.get(rid, buf["sampling_params"].extra_args or {})
                for rid, buf in zip(input_batch.req_ids, buffers)
            ],
            discard_mask=discard,
        )
        return inputs

    def postprocess_model_output(
        self, model_output: torch.Tensor, input_batch: InputBatch, req_states: RequestState
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        # Acoustic jobs finish after the AR slot is released. The output hook
        # publishes their request-keyed audio separately, including idle steps.
        return model_output, {}

    def custom_sampler(self, sampler: Sampler):
        config = getattr(self, "vllm_config", None)
        if config is None or config.speculative_config is None:
            return Yue2Sampler(sampler, self), None
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        wrapped = Yue2VerificationSampler(sampler, self)
        return wrapped, RejectionSampler(wrapped, config.speculative_config, sampler.req_states.device)


class Yue2Sampler(OmniSampler):
    def __init__(self, base_sampler: Sampler, state: Yue2ModelState):
        super().__init__(base_sampler)
        self.state = state

    def sample_step(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
        grammar_output: GrammarOutput | None,
        standard_sample: StandardSample,
    ) -> OmniSamplingOutput:
        if all(is_warmup_request(rid) for rid in input_batch.req_ids):
            return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        if grammar_output is not None or input_batch.num_draft_tokens:
            raise ValueError("YuE2 does not support grammar or speculative sampling")
        model = self.state.model
        logits = model.compute_logits(hidden_states[input_batch.logits_indices])
        sampled = model.sample(
            logits,
            None,
            device_history=(
                req_states.all_token_ids.gpu,
                input_batch.idx_mapping,
                req_states.total_len.gpu,
                input_batch.input_ids[input_batch.logits_indices],
            ),
        )
        if sampled is None:
            raise RuntimeError("YuE2's model-owned sampler did not return tokens")
        if forced_rows := self.state._forced_rows:
            controls = torch.tensor(forced_rows, dtype=torch.long, pin_memory=hidden_states.is_cuda)
            indices, values = controls.to(hidden_states.device, non_blocking=True).unbind(1)
            values = values.to(sampled.sampled_token_ids.dtype)
            sampled.sampled_token_ids[:, 0].index_copy_(0, indices, values)
        count, rejected = get_num_sampled_and_rejected(
            torch.ones(input_batch.num_reqs, dtype=torch.int32, device=hidden_states.device),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            req_states.prefill_len.gpu,
        )
        output = SamplerOutput(
            sampled_token_ids=sampled.sampled_token_ids,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=count,
            num_rejected=rejected,
        )
        return OmniSamplingOutput(output, count, rejected, include_hidden_states=False)


class Yue2VerificationSampler(Yue2Sampler):
    """Use native MRv2 rejection with YuE2 scores, including each row's draft prefix."""

    def __init__(self, base_sampler, state):
        super().__init__(base_sampler, state)
        self.limits = torch.full_like(self.req_states.prompt_len.gpu, SEMANTIC_SAMPLING["max_tokens"])

    def add_request(self, req_idx, sampling_params):
        args = sampling_params.extra_args or {}
        self.limits[req_idx] = args.get(KEY_MAX_AUDIO_FRAMES, SEMANTIC_SAMPLING["max_tokens"])
        self.base_sampler.add_request(req_idx, sampling_params)

    def apply_sampling_params(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        skip_top_k_top_p=False,
    ):
        from vllm_omni.model_executor.models.cosyvoice3.dspark import verification_history

        from .dspark import semantic_logits

        if not self.state.model._states:
            return self.base_sampler.apply_sampling_params(
                logits,
                expanded_idx_mapping,
                idx_mapping,
                idx_mapping_np,
                pos,
                input_ids,
                expanded_local_pos,
                seq_lens_upper_bound_np,
                skip_top_k_top_p,
            )
        rows = expanded_idx_mapping.long()
        prompt = self.req_states.prompt_len.gpu
        history = verification_history(
            self.req_states.all_token_ids.gpu,
            prompt,
            rows,
            pos,
            input_ids,
            expanded_local_pos,
            SEMANTIC_SAMPLING["penalty_window"],
        )
        return semantic_logits(
            logits, history, pos + 1 - prompt[rows], logits.shape[-1], torch.float32, self.limits[rows]
        )

    def sample_step(self, hidden_states, input_batch, req_states, grammar_output, standard_sample):
        if not input_batch.num_draft_tokens or grammar_output is not None:
            return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        return OmniSamplingOutput(*standard_sample(hidden_states, input_batch, None), include_hidden_states=False)
