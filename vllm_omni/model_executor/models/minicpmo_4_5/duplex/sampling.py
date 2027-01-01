# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapt the MiniCPM duplex policy to MRv2's request slots and sampler output."""

import copy
import weakref
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import torch
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_omni.model_executor.duplex_action_capture import publish_action_capture
from vllm_omni.model_executor.duplex_sampling import DuplexSamplingHelper, DuplexSamplingRow
from vllm_omni.utils.device_copy import index_to_device
from vllm_omni.worker.omni_sampler import OmniSampler, OmniSamplingOutput


class DuplexSampleRing:
    """Two reusable D2H slots. Each reader retains the returned host tensor until commit."""

    def __init__(self) -> None:
        self._slots: list[tuple[torch.Tensor, weakref.ReferenceType[torch.Tensor], torch.Event | None] | None] = [
            None,
            None,
        ]
        self._cursor = 0

    def copy(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Event | None]:
        """Retire a slot if a reader or an abandoned asynchronous transfer still owns it."""
        index = self._cursor
        self._cursor ^= 1
        slot, self._slots[index] = self._slots[index], None
        pinned = source.device.type == "cuda"
        count = source.shape[0]
        if (
            slot is None
            or slot[1]() is not None
            or (slot[2] is not None and not slot[2].query())
            or slot[0].shape[0] < count
            or slot[0].shape[1:] != source.shape[1:]
            or slot[0].dtype != source.dtype
            or slot[0].is_pinned() != pinned
        ):
            with torch.inference_mode(False):
                buf = torch.empty(
                    (max(count, 32), *source.shape[1:]), device="cpu", dtype=source.dtype, pin_memory=pinned
                )
        else:
            buf = slot[0]
        host = buf[:count]
        ready = torch.Event(device=source.device) if pinned else None
        host.copy_(source, non_blocking=pinned)
        if ready is not None:
            ready.record()
        self._slots[index] = (buf, weakref.ref(host), ready)
        return host, ready


@dataclass(slots=True)
class _StepSamplingCache:
    batch: Any
    infos: dict[str, Any]
    device: torch.device
    rows: tuple[DuplexSamplingRow, ...]
    metadata: SimpleNamespace
    key: list[tuple[Any, ...]]


def _sampling_info_key(input_batch: Any, infos: dict[str, Any]) -> list[tuple[Any, ...]] | None:
    """Snapshot fields copied into rows/metadata. Payloads stay live, captures are copied."""
    key = []
    for req_id in input_batch.req_ids:
        info = infos.get(req_id)
        if type(info) is not dict:
            return None
        duplex = info.get("duplex")
        if type(duplex) is not dict or duplex.get("data_plane") is not True or duplex.get("action_capture") is not None:
            return None
        sp = info.get("sampling_params")
        if sp is None:
            return None
        epoch = duplex.get("epoch")
        if epoch is not None and type(epoch) is not int:
            return None
        fields = (
            req_id,
            duplex.get("session_id"),
            duplex.get("seq"),
            epoch,
            id(duplex.get("payload")),
            sp.seed,
            sp.temperature,
            sp.top_k,
            sp.top_p,
            getattr(sp, "max_tokens", None),
        )
        if any(v is not None and type(v) not in (int, float, str) for v in fields):
            return None
        key.append(fields)
    return key


def _sampling_context(input_batch: Any, infos: dict[str, Any]) -> SimpleNamespace:
    """Present request parameters and intermediate payloads to DuplexSamplingHelper."""
    params = [
        (infos.get(str(request_id)) or {}).get("sampling_params") or SimpleNamespace()
        for request_id in input_batch.req_ids
    ]
    return SimpleNamespace(
        input_batch=SimpleNamespace(
            req_ids=input_batch.req_ids,
            temperature_cpu=[getattr(sp, "temperature", None) for sp in params],
            top_k_cpu=[getattr(sp, "top_k", None) for sp in params],
            top_p_cpu=[getattr(sp, "top_p", None) for sp in params],
        ),
        model_intermediate_buffer=infos,
        requests={
            str(request_id): SimpleNamespace(sampling_params=sp) for request_id, sp in zip(input_batch.req_ids, params)
        },
    )


class MiniCPMO45DuplexSampler(OmniSampler):
    """Keep policy RNG/session state separate from the stock MRv2 sampler."""

    def __init__(self, base_sampler: Any, model: Any) -> None:
        super().__init__(base_sampler)
        self.model = model
        self.generators: dict[str, torch.Generator] = {}
        self._helper = DuplexSamplingHelper()
        self._histories: dict[str, tuple[tuple[int, int, int | None], list[int]]] = {}
        self._pending_history: Any = None
        self._history_host_ring = DuplexSampleRing()
        self._step_sampling_cache: _StepSamplingCache | None = None
        self._native_duplex_slots: set[int] = set()
        model._mrv2_duplex_sampler = self

    def mark_native_duplex_slot(self, req_idx: int, enabled: bool) -> None:
        """Mark only the next sampler admission for this MRv2 slot."""
        if enabled:
            self._native_duplex_slots.add(req_idx)
        else:
            self._native_duplex_slots.discard(req_idx)

    def add_request(self, req_idx: int, sampling_params: Any) -> None:
        """Skip prompt counts only when native sampling owns the observable result."""
        native = req_idx in self._native_duplex_slots
        self._native_duplex_slots.discard(req_idx)
        token_ids = getattr(self.model, "_minicpmo45_native_duplex_token_ids", None)
        if (
            native
            and sampling_params is not None
            and getattr(self.model, "model_stage", None) == "llm"
            and getattr(getattr(self.model, "vllm_config", None), "speculative_config", None) is None
            and callable(token_ids)
            and token_ids().get("unit_token_id", -1) >= 0
            and getattr(sampling_params, "logprobs", None) is None
            and not getattr(sampling_params, "logprob_token_ids", None)
            and not getattr(self.base_sampler, "return_sampling_mask", False)
            and (
                getattr(sampling_params, "repetition_penalty", 1.0) != 1.0
                or getattr(sampling_params, "frequency_penalty", 0.0) != 0.0
                or getattr(sampling_params, "presence_penalty", 0.0) != 0.0
            )
        ):
            neutral_sp = copy.copy(sampling_params)
            neutral_sp.repetition_penalty = 1.0
            neutral_sp.frequency_penalty = 0.0
            neutral_sp.presence_penalty = 0.0
            self.base_sampler.add_request(req_idx, neutral_sp)
            # A penalty normally forces FP32 processing for the entire batch.
            # Keep that dispatch for ordinary rows alongside partial prefills.
            if (needs_processing := getattr(self.base_sampler, "needs_logits_processing", None)) is not None:
                needs_processing[req_idx] = True
            return
        self.base_sampler.add_request(req_idx, sampling_params)

    def forget_requests(self, request_ids) -> None:
        self._step_sampling_cache = None
        for request_id in request_ids:
            self.generators.pop(request_id, None)
            self._histories.pop(request_id, None)
            self._helper.active_request_ids.discard(request_id)
            getattr(self.model, "_mrv2_sampling_infos", {}).pop(request_id, None)

    def _commit_history(self):
        pending, self._pending_history = self._pending_history, None
        if pending is None:
            return
        entries, host, ready = pending
        if ready is not None:
            # Wait only for the previous sample, never for this step's forward.
            ready.synchronize()
        if host.ndim == 2:
            host = host[:, 0]
        for (req_id, cached), token in zip(entries, host.tolist()):
            if self._histories.get(req_id) is cached:
                cached[1].append(int(token))

    def _defer_history(self, rows, sampled_ids):
        pending = getattr(self.model, "_minicpmo45_duplex_pending_samples", None)
        if pending is not None and pending.row_idxs == list(range(len(rows))):
            # The normal policy already snapshots final IDs with its latch
            # updates. Share that owned host buffer/event; do not copy twice.
            host, ready = pending.host, pending.event
        else:
            # Mixed lookahead/re-emitted EOS rows or the synchronous policy
            # fallback still need one owned snapshot of the final result.
            host, ready = self._history_host_ring.copy(sampled_ids.reshape(-1))
        self._pending_history = ([(row.request_id, self._histories[row.request_id]) for row in rows], host, ready)

    def _sampling_rows(self, input_batch):
        infos = getattr(self.model, "_mrv2_sampling_infos", {})
        runner = _sampling_context(input_batch, infos)
        for request_id in input_batch.req_ids:
            self._helper.refresh_active_request(runner, request_id)
        return infos, self._helper.rows(runner)

    def _metadata(self, input_batch, rows, infos, device):
        """Reuse prior sampled IDs instead of synchronously reading the device ledger.

        Without speculative decoding, the CPU scheduled lengths are exact.
        Only admission/replay with an uncached output prefix needs a ledger read.
        The normal prefill and decode paths use host metadata and the previous
        step's asynchronous sampled-ID snapshot.
        """
        self._commit_history()
        histories, params, generators = [], [], {}
        for local_row, row in enumerate(rows):
            slot = int(input_batch.idx_mapping_np[row.row_idx])
            prompt_len = int(self.req_states.prompt_len.np[slot])
            end = int(input_batch.num_computed_tokens_np[row.row_idx]) + int(
                input_batch.num_scheduled_tokens[row.row_idx]
            )
            key = (slot, prompt_len, row.seq)
            previous_key, history = self._histories.get(row.request_id, (None, []))
            if key != previous_key:
                history = []
            elif end - prompt_len < len(history):
                del history[max(0, end - prompt_len) :]
            start = prompt_len + len(history)
            if end > start:
                history.extend(self.req_states.all_token_ids.gpu[slot, start:end].tolist())
            self._histories[row.request_id] = (key, history)
            histories.append(list(history))
            sp = infos[row.request_id]["sampling_params"]
            params.append(sp)
            if sp.seed is not None:
                generator = self.generators.get(row.request_id)
                if generator is None:
                    generator = torch.Generator(device=device).manual_seed(sp.seed)
                    self.generators[row.request_id] = generator
                generators[local_row] = generator
        return SimpleNamespace(
            output_token_ids=histories,
            generators=generators,
            temperature=torch.tensor([sp.temperature for sp in params]),
            top_k=torch.tensor([sp.top_k for sp in params]),
            top_p=torch.tensor([sp.top_p for sp in params]),
            all_greedy=all(sp.temperature <= 0 for sp in params),
        )

    def _eligible_rows(self, input_batch, infos):
        """Exclude partial prefills before either sampler touches latches or generators."""
        helper = self._helper
        runner = _sampling_context(input_batch, infos)
        for request_id in input_batch.req_ids:
            helper.refresh_active_request(runner, request_id)
        rows = helper.rows(runner)
        if rows and input_batch.num_draft_tokens:
            raise RuntimeError("Draft batches must enter DuplexDSparkVerifier")
        return tuple(
            row
            for row in rows
            if not input_batch.is_prefilling_np[row.row_idx]
            or int(input_batch.num_computed_prefill_tokens_np[row.row_idx])
            + int(input_batch.num_scheduled_tokens[row.row_idx])
            >= int(input_batch.prefill_len_np[row.row_idx])
        )

    def _try_fast_binary_sample_step(self, hidden_states, input_batch, grammar_output):
        """Skip the head only for a complete batch of policy-forced prefill rows."""
        fast_fn = getattr(self.model, "_try_sample_duplex_binary_from_hidden", None)
        if (
            not callable(fast_fn)
            or grammar_output is not None
            or input_batch.num_draft_tokens
            or input_batch.num_reqs <= 0
            or not bool(input_batch.is_prefilling_np[: input_batch.num_reqs].all())
        ):
            return None, None
        infos = getattr(self.model, "_mrv2_sampling_infos", {})
        rows = self._eligible_rows(input_batch, infos)
        if len(rows) != input_batch.num_reqs:
            return None, None
        hidden = getattr(hidden_states, "text_hidden_states", hidden_states)
        device = hidden.device if isinstance(hidden, torch.Tensor) else input_batch.seq_lens.device
        metadata = self._metadata(input_batch, rows, infos, device)
        key = _sampling_info_key(input_batch, infos)
        policy_output = fast_fn(hidden_states, input_batch, rows, metadata)
        if policy_output is None:
            cache = _StepSamplingCache(input_batch, infos, device, rows, metadata, key) if key is not None else None
            return None, cache
        self._defer_history(rows, policy_output.sampled_token_ids)
        output = self._policy_sampler_output(input_batch, policy_output)
        return OmniSamplingOutput(output, output.num_sampled, output.num_rejected), None

    def sample_step(self, hidden_states, input_batch, req_states, grammar_output, standard_sample):
        # Publish the Thinker payload through the MRv2 output-channel contract:
        # its latent row ledger is inter-stage only. The full-payload fallback
        # mirrors it into multimodal_output too, so every llm2tts row would be
        # accumulated twice and the per-unit ledger lookup would fail.
        self._step_sampling_cache = None
        try:
            output, self._step_sampling_cache = self._try_fast_binary_sample_step(
                hidden_states, input_batch, grammar_output
            )
            if output is None:
                output = super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        finally:
            self._step_sampling_cache = None
        request_sessions = getattr(self.model, "_minicpmo45_duplex_request_sessions", None) or {}
        helper = getattr(self.model, "_minicpmo45_duplex_data_plane_helper", None)
        sessions = getattr(helper, "sessions", None) or {}
        speech_yield = []
        for request_id in input_batch.req_ids:
            state = sessions.get(request_sessions.get(str(request_id)))
            speech_yield.append(int(state is not None and state.keep_listen_this_step))
            if state is not None:
                state.keep_listen_this_step = False

        def finalize(payload: dict[str, Any], num_sampled: list[int]) -> dict[str, Any]:
            return {**payload, "duplex_speech_yield": speech_yield}

        finalize._preserves_owned_snapshot = True  # type: ignore[attr-defined]
        output = replace(output, include_hidden_states=False, finalize_multimodal=finalize)
        # The step's capture payloads ride the dedicated field, never multimodal_outputs.
        producer = getattr(self.model, "_action_capture_producer", None)
        entries = producer.take_step() if producer is not None else {}
        return publish_action_capture(output, entries) if entries else output

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> SamplerOutput:
        infos = getattr(self.model, "_mrv2_sampling_infos", {})
        cached = self._step_sampling_cache
        self._step_sampling_cache = None
        if (
            cached is not None
            and cached.batch is input_batch
            and cached.infos is infos
            and cached.device == logits.device
            and cached.key == _sampling_info_key(input_batch, infos)
        ):
            rows, metadata = cached.rows, cached.metadata
        else:
            rows = self._eligible_rows(input_batch, infos)
            metadata = self._metadata(input_batch, rows, infos, logits.device) if rows else None
        row_idxs = [row.row_idx for row in rows]
        if logits.shape[0] == input_batch.num_reqs and row_idxs == list(range(input_batch.num_reqs)):
            # Every row follows the policy: skip the index upload and the
            # full-vocabulary gather. The policy's force-listen mask
            # then lands on the logits a fallback sampler would read.
            selected, policy_logits = None, logits
        else:
            selected = index_to_device(row_idxs, logits.device)
            policy_logits = logits.index_select(0, selected)
        self.model.prepare_duplex_sampling(
            policy_logits,
            metadata,
            rows if selected is None else tuple(replace(row, row_idx=i) for i, row in enumerate(rows)),
        )
        if not rows:
            return self.base_sampler(logits, input_batch)
        policy_output = self.model.sample(policy_logits, metadata)
        if policy_output is None:
            return self.base_sampler(logits, input_batch)
        self._defer_history(rows, policy_output.sampled_token_ids)
        if len(rows) != input_batch.num_reqs:
            # The stock sampler owns counts/logprobs for any ordinary rows.
            output = self.base_sampler(logits, input_batch)
            output.sampled_token_ids.index_copy_(0, selected, policy_output.sampled_token_ids.long())
            return output
        return self._policy_sampler_output(input_batch, policy_output)

    def _policy_sampler_output(self, input_batch, policy_output) -> SamplerOutput:
        """Report the same MRv2 token counts for projected and forced rows."""
        counts, rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=policy_output.sampled_token_ids.long(),
            logprobs_tensors=policy_output.logprobs_tensors,
            num_nans=None,
            num_sampled=counts,
            num_rejected=rejected,
        )


class DuplexDSparkVerifier:
    """Verify deterministic drafts with target draws under the native duplex policy.

    Advance the session and its RNG only for committed positions. Never sample
    the rejected suffix. Each draft batch includes a final bonus logit.
    """

    def __init__(self, policy, ordinary, width):
        self.policy = policy
        self.ordinary = ordinary
        self.width = width

    def __getattr__(self, name):
        return getattr(self.ordinary, name)

    def __call__(self, logits, input_batch, draft_logits=None):
        from copy import copy

        b = input_batch
        policy = self.policy
        model = policy.model
        infos, rows = policy._sampling_rows(b)
        if not rows:
            return self.ordinary(logits, b, draft_logits)
        if len(rows) != b.num_reqs:
            # The scheduler clears mixed-batch drafts before booking. Keep
            # native sampling for duplex rows and stock sampling for chat.
            if not b.num_draft_tokens:
                return policy(logits, b)
            raise RuntimeError("Mixed duplex and chat batches must not carry DSpark drafts")
        offsets = b.cu_num_logits_np
        widths = offsets[1:] - offsets[:-1] - 1
        base = copy(b)
        base.num_scheduled_tokens = b.num_scheduled_tokens[: b.num_reqs] - widths
        active = [
            r
            for r in rows
            if not b.is_prefilling_np[r.row_idx]
            or b.num_computed_prefill_tokens_np[r.row_idx] + base.num_scheduled_tokens[r.row_idx]
            >= b.prefill_len_np[r.row_idx]
        ]
        if len(active) != len(rows) and any(widths[r.row_idx] for r in rows if r not in active):
            raise RuntimeError("Partial prefills cannot carry draft tokens")
        meta = policy._metadata(base, active, infos, logits.device)
        local = {r.row_idx: i for i, r in enumerate(active)}
        proposed = b.input_ids[b.logits_indices].tolist()
        stops = model._minicpmo45_chunk_terminator_token_ids(model._minicpmo45_native_duplex_token_ids())
        result = [[-1] * (self.width + 1) for _ in rows]
        counts = [1] * len(rows)
        steps = 1 if any(r.action_capture is not None for r in active) else self.width + 1
        for depth in range(steps):
            if not active:
                break
            indices = [int(offsets[r.row_idx]) + depth for r in active]
            step = logits.index_select(0, index_to_device(indices, logits.device))
            m = meta
            if depth:
                selected = [local[r.row_idx] for r in active]
                m = SimpleNamespace(
                    output_token_ids=[meta.output_token_ids[i] for i in selected],
                    generators={j: meta.generators[i] for j, i in enumerate(selected) if i in meta.generators},
                    temperature=meta.temperature[selected],
                    top_k=meta.top_k[selected],
                    top_p=meta.top_p[selected],
                )
                m.all_greedy = bool((m.temperature <= 0).all())
            model.prepare_duplex_sampling(step, m, tuple(replace(r, row_idx=j) for j, r in enumerate(active)))
            output = model.sample(step, m)
            if output is None:
                raise RuntimeError("MiniCPM-o duplex policy declined a DSpark verification draw")
            sampled = output.sampled_token_ids.flatten().tolist()
            onward = []
            for r, token, pos in zip(active, sampled, indices, strict=True):
                i = r.row_idx
                result[i][depth] = token
                counts[i] = depth + 1
                meta.output_token_ids[local[i]].append(token)
                policy._histories[r.request_id][1].append(token)
                # Completing prefill rows can have padded logit slots, never real drafts.
                if (
                    not b.is_prefilling_np[i]
                    and token not in stops
                    and depth < widths[i]
                    and proposed[pos + 1] == token
                ):
                    onward.append(r)
            active = onward
        counts, rejected = get_num_sampled_and_rejected(
            b.seq_lens.new_tensor(counts), b.seq_lens, b.cu_num_logits, b.idx_mapping, policy.req_states.prefill_len.gpu
        )
        return SamplerOutput(
            sampled_token_ids=torch.tensor(result, device=logits.device, dtype=torch.long),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=counts,
            num_rejected=rejected,
        )
