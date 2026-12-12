# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MRv2 lifecycle for PersonaPlex's model-owned duplex and Live frame state."""

from typing import Any

import torch

from vllm_omni.config.live_session import LIVE_PREEMPTED_KEY
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.personaplex.live.stage0 import LIVE_KEY
from vllm_omni.utils.device_copy import index_to_device
from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState


class PersonaPlexModelState(OmniModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        if vllm_config.speculative_config is not None:
            raise ValueError("PersonaPlex MRv2 requires non-speculative sampling")
        super().__init__(vllm_config, model, encoder_cache, device)
        self._turn_codes = None

    def run_preprocess(self, input_batch, model_inputs, req_states=None, mtp_batch_descriptor_dispatcher=None) -> None:
        # Write into the runner's captured embedding buffer. The model's batch
        # hook owns Mimi state and can fill complete live-append rows directly.
        input_ids = model_inputs.get("input_ids")
        if input_ids is None:
            input_ids = input_batch.input_ids
        embeds = model_inputs.get("inputs_embeds")
        if embeds is None:
            embeds = self.model.embed_input_ids(input_ids)
            model_inputs["inputs_embeds"] = embeds
        req_ids = input_batch.req_ids
        slots = input_batch.idx_mapping_np[: input_batch.num_reqs].tolist()
        buffers = dict(zip(req_ids, (self.intermediate_buffer.buffers[slot] for slot in slots), strict=True))
        starts = input_batch.query_start_loc_np[: input_batch.num_reqs].tolist()
        counts = input_batch.num_scheduled_tokens[: input_batch.num_reqs].tolist()
        computed = input_batch.num_computed_tokens_np[: input_batch.num_reqs].tolist()
        prompt_lens = input_batch.prefill_len_np[: input_batch.num_reqs].tolist()
        handled = self.model.preprocess_batch(
            req_ids=req_ids,
            model_intermediate_buffer=buffers,
            device=embeds.device,
            input_ids=input_ids,
            inputs_embeds=embeds,
            token_offsets=starts,
            num_scheduled_tokens=counts,
            num_computed_tokens=computed,
            prompt_lens=prompt_lens,
        )
        decode = []
        for row, (req_id, slot, start, count, offset, prompt_len) in enumerate(
            zip(req_ids, slots, starts, counts, computed, prompt_lens, strict=True)
        ):
            if req_id in handled:
                continue
            info = dict(buffers[req_id])
            info.update(
                request_id=req_id,
                duplex_token_offset=offset,
                duplex_prompt_len=prompt_len,
                _omni_num_computed_tokens=offset,
                _omni_prompt_len=prompt_len,
                _omni_is_prefill=offset < prompt_len,
            )
            ids, embedding, updates = self.model.preprocess(
                input_ids[start : start + count], embeds[start : start + count], **info
            )
            input_ids[start : start + count].copy_(ids)
            embeds[start : start + count].copy_(embedding)
            mtp_inputs = updates.pop("mtp_inputs", None)
            self.intermediate_buffer.update(slot, updates, self.model.gpu_resident_buffer_keys)
            if offset >= prompt_len and count == 1 and mtp_inputs is not None:
                decode.append((row, slot, start, mtp_inputs))
        self._turn_codes = None
        if decode:
            indices = index_to_device([entry[2] for entry in decode], embeds.device)
            hidden = torch.cat([entry[3][0] for entry in decode])
            text_step = torch.cat([entry[3][1] for entry in decode])
            frame_embeds, codes = self.model.talker_mtp(
                input_ids.index_select(0, indices), embeds.index_select(0, indices), hidden, text_step
            )
            embeds.index_copy_(0, indices, frame_embeds)
            self._turn_codes = (indices, codes)
            for entry, code in zip(decode, codes.split(1), strict=True):
                self.intermediate_buffer.update(
                    entry[1], {"codes": {"audio": code}}, self.model.gpu_resident_buffer_keys
                )

    def postprocess_model_output(self, model_output, input_batch, req_states):
        hidden = model_output.text_hidden_states if isinstance(model_output, OmniOutput) else model_output
        is_duplex = getattr(self.model.vllm_config.model_config, "session_mode", "turn") == "duplex"
        if not is_duplex:
            live_outputs = self._live_step_outputs(hidden, input_batch)
            if live_outputs is not None:
                return hidden, live_outputs
            if self._turn_codes is None:
                return hidden, {}
        codes = torch.zeros(
            (input_batch.num_tokens, self.model.num_active_codebooks), dtype=torch.long, device=hidden.device
        )
        valid = torch.zeros(input_batch.num_tokens, dtype=torch.bool, device=hidden.device)
        if self._turn_codes is not None:
            indices, values = self._turn_codes
            self._turn_codes = None
            codes.index_copy_(0, indices, values[:, : self.model.num_active_codebooks])
            valid.index_fill_(0, indices, True)
        return hidden, {"codes": {"audio": codes}, "meta": {"codec_frame_valid": valid}}

    def _live_step_outputs(self, hidden: torch.Tensor, input_batch) -> dict[str, Any] | None:
        """Per-request agent codes for the Live sessions in this step's batch.

        A Live frame's depformer step runs in the next frame's ``preprocess``
        (``live/stage0.py``), so the codes it produced trail by one frame.
        They are emitted as one entry per batch row, since a Live row's codes
        have no token axis. None: no Live request in the batch.
        """
        live = getattr(self.model, "_personaplex_live_stage0", None)
        if live is None:
            return None
        buffers = self.intermediate_buffer.gather(input_batch)
        live_rows = {
            row: str(info["req_id"])
            for row, info in enumerate(buffers)
            if isinstance(info, dict) and LIVE_KEY in info and info.get("req_id") is not None
        }
        if not live_rows:
            return None
        turn_codes = None
        turn_valid = None
        if self._turn_codes is not None:
            # A turn-mode request in the same batch uses the same token axis as
            # the duplex/turn path; keep its rows aligned with each request.
            indices, values = self._turn_codes
            self._turn_codes = None
            turn_codes = torch.zeros(
                (input_batch.num_tokens, self.model.num_active_codebooks),
                dtype=torch.long,
                device=hidden.device,
            )
            turn_valid = torch.zeros(input_batch.num_tokens, dtype=torch.bool, device=hidden.device)
            turn_codes.index_copy_(0, indices, values[:, : self.model.num_active_codebooks])
            turn_valid.index_fill_(0, indices, True)
        spans = self._request_token_spans(input_batch)
        empty = torch.empty((0, self.model.dep_q), dtype=torch.long, device=hidden.device)
        per_request: list[torch.Tensor] = []
        per_valid: list[torch.Tensor] = []
        preempted: list[bool] = []
        for row in range(input_batch.num_reqs):
            request_id = live_rows.get(row)
            if request_id is not None:
                codes = live.take_codes(request_id)
                per_request.append(codes if codes is not None else empty)
                per_valid.append(torch.tensor([codes is not None], dtype=torch.bool, device=hidden.device))
                preempted.append(live.is_preempted(request_id))
                continue
            start, end = spans[row]
            per_request.append(turn_codes[start:end] if turn_codes is not None else empty)
            per_valid.append(
                turn_valid[start:end]
                if turn_valid is not None
                else torch.zeros(0, dtype=torch.bool, device=hidden.device)
            )
            preempted.append(False)
        outputs: dict[str, Any] = {"codes": {"audio": per_request}, "meta": {"codec_frame_valid": per_valid}}
        if any(preempted):
            outputs[LIVE_PREEMPTED_KEY] = preempted
        return outputs

    def post_sample(
        self,
        input_batch,
        text_hidden,
        sampled_token_ids,
        multimodal_outputs,
        mtp_batch_descriptor_dispatcher=None,
    ) -> None:
        if getattr(self.model.vllm_config.model_config, "session_mode", "turn") != "duplex":
            return
        if sampled_token_ids.ndim != 2 or sampled_token_ids.shape[1] != 1:
            raise ValueError("PersonaPlex duplex requires one sampled text token per request")
        # This CPU metadata determines the same kept rows as the non-speculative sampler.
        rows = [
            row
            for row in range(input_batch.num_reqs)
            if input_batch.num_computed_tokens_np[row] + input_batch.num_scheduled_tokens[row]
            >= input_batch.prefill_len_np[row]
            and self.intermediate_buffer.buffers[int(input_batch.idx_mapping_np[row])]
            .get("duplex", {})
            .get("data_plane")
            is True
            and not self.intermediate_buffer.buffers[int(input_batch.idx_mapping_np[row])]
            .get("duplex", {})
            .get("stage0_stale", False)
        ]
        if not rows:
            return
        req_ids = [input_batch.req_ids[row] for row in rows]
        infos = [self.intermediate_buffer.buffers[int(input_batch.idx_mapping_np[row])] for row in rows]
        indices = index_to_device(rows, text_hidden.device)
        last_tokens = input_batch.query_start_loc.index_select(0, indices + 1).long() - 1
        if rows == list(range(len(rows))):
            text_tokens = sampled_token_ids[: len(rows)].reshape(-1)
        else:
            text_tokens = sampled_token_ids.index_select(0, indices).reshape(-1)
        if input_batch.num_tokens == input_batch.num_reqs and len(rows) == input_batch.num_reqs:
            hidden = text_hidden[: len(rows)]
        else:
            hidden = text_hidden.index_select(0, last_tokens)
        # This entry point retains the model-owned teacher gather, depformer
        # graph replay and runtime commit. Its output is copied into this step's
        # owned tensor before another replay can reuse model-local buffers.
        codes = self.model.post_sample_talker_mtp(
            input_ids=text_tokens,
            hidden_states=hidden,
            req_ids=req_ids,
            req_infos=infos,
        )
        multimodal_outputs["codes"]["audio"].index_copy_(0, last_tokens, codes)
        multimodal_outputs["meta"]["codec_frame_valid"].index_fill_(0, last_tokens, True)
