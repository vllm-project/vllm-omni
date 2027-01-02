# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapt the MiniCPM duplex policy to MRv2's request slots and sampler output."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import torch
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_omni.model_executor.duplex_action_capture import publish_action_capture
from vllm_omni.model_executor.duplex_sampling import DuplexSamplingHelper
from vllm_omni.utils.device_copy import index_to_device
from vllm_omni.worker.omni_sampler import OmniSampler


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
        model._mrv2_duplex_sampler = self

    turn_end_enabled = False

    def propose_turn_end(self, row, info: dict[str, Any]) -> int | None:
        """Return one candidate from the text just committed by the native sampler."""
        from vllm_omni.worker.ngram_adapter import duplex_turn_end_allowed

        params = info["sampling_params"]
        if (
            not duplex_turn_end_allowed(info.get("duplex"))
            or row.temperature != 0
            or params.logprobs is not None
            or params.prompt_logprobs is not None
            or params.structured_outputs is not None
        ):
            return None
        self._commit_history()
        entry = self._histories.get(row.request_id)
        if entry is None or not entry[1]:
            return None
        self.model._commit_minicpmo45_duplex_pending_samples()
        helper = getattr(self.model, "_minicpmo45_duplex_data_plane_helper", None)
        sessions = getattr(helper, "sessions", {})
        request_sessions = getattr(self.model, "_minicpmo45_duplex_request_sessions", {})
        state = sessions.get(request_sessions.get(row.request_id))
        if state is None or state.current_turn_ended or state.in_delegate_unit:
            return None
        tokenizer = self.model._minicpmo45_tokenizer()
        if tokenizer is None:
            return None
        token = entry[1][-1]
        if token in tokenizer.all_special_ids:
            return None
        text = tokenizer.decode([token], skip_special_tokens=True).rstrip()
        turn_end = self.model._minicpmo45_native_duplex_token_ids().get("turn_eos_token_id", -1)
        if turn_end < 0 or turn_end in params.all_stop_token_ids:
            return None
        return turn_end if text.endswith((".", "!", "?", "\u3002", "\uff01", "\uff1f")) else None

    def forget_requests(self, request_ids) -> None:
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
        for (req_id, cached), token in zip(entries, host.tolist()):
            if self._histories.get(req_id) is cached:
                cached[1].append(int(token))

    def _defer_history(self, rows, sampled_ids):
        pending = getattr(self.model, "_minicpmo45_duplex_pending_samples", None)
        if pending is not None and pending.row_idxs == list(range(len(rows))):
            # The normal policy already snapshots final IDs with its latch
            # updates. Share that owned host buffer/event; do not copy twice.
            host, ready = pending.host[:, 0], pending.event
        else:
            # Mixed lookahead/re-emitted EOS rows or the synchronous policy
            # fallback still need one owned snapshot of the final result.
            tokens = sampled_ids.reshape(-1)
            use_npu = tokens.device.type == "npu" and getattr(self.model, "_colocated_npu_duplex", False)
            host = torch.empty(tokens.shape, dtype=tokens.dtype, pin_memory=tokens.device.type == "cuda" or use_npu)
            host.copy_(tokens, non_blocking=True)
            ready = (
                torch.npu.Event()
                if use_npu
                else torch.Event(device=tokens.device)
                if tokens.device.type == "cuda"
                else None
            )
            if ready is not None:
                ready.record()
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

    def sample_step(self, hidden_states, input_batch, req_states, grammar_output, standard_sample):
        # Publish the Thinker payload through the MRv2 output-channel contract:
        # its latent row ledger is inter-stage only. The full-payload fallback
        # mirrors it into multimodal_output too, so every llm2tts row would be
        # accumulated twice and the per-unit ledger lookup would fail.
        output = super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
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

        output = replace(output, include_hidden_states=False, finalize_multimodal=finalize)
        # The step's capture payloads ride the dedicated field, never multimodal_outputs.
        producer = getattr(self.model, "_action_capture_producer", None)
        entries = producer.take_step() if producer is not None else {}
        return publish_action_capture(output, entries) if entries else output

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> SamplerOutput:
        infos, rows = self._sampling_rows(input_batch)
        if rows and input_batch.num_draft_tokens:
            raise RuntimeError("Draft batches must enter DuplexDSparkVerifier")
        # Partial prefills are discarded by the runner and must not mutate the
        # policy latches or advance their generators.
        rows = tuple(
            row
            for row in rows
            if not input_batch.is_prefilling_np[row.row_idx]
            or int(input_batch.num_computed_prefill_tokens_np[row.row_idx])
            + int(input_batch.num_scheduled_tokens[row.row_idx])
            >= int(input_batch.prefill_len_np[row.row_idx])
        )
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
            policy_logits, metadata, tuple(replace(row, row_idx=i) for i, row in enumerate(rows))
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
            raise RuntimeError("Mixed duplex and chat batches must not carry drafts")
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
                raise RuntimeError("MiniCPM-o duplex policy declined a verification draw")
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
