# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 batch lifecycle, batched zero-sync preprocess, and async D2H audio sampling for Haru."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.model_executor.models.haru.runtime import HaruRuntime
from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState
from vllm_omni.worker.omni_sampler import OmniSampler, OmniSamplingOutput, StandardSample
from vllm_omni.worker.warmup import is_warmup_request

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.haru.haru import HaruForConditionalGeneration


@dataclass
class HaruStreamingAudioSnapshot:
    """Async D2H snapshot for one batched Haru audio frame (single contiguous copy on copy_stream)."""

    audio: torch.Tensor | None  # [K, 3200] int16 on GPU before to_cpu, pinned CPU after to_cpu
    active_rows: list[int]
    num_reqs: int
    sample_rate: torch.Tensor
    has_discarded: torch.Tensor | None = None

    def to_cpu(
        self,
        copy_stream: torch.cuda.Stream,
        copy_tensor: Callable[[torch.Tensor], torch.Tensor],
    ) -> HaruStreamingAudioSnapshot:
        del copy_stream
        audio_cpu = copy_tensor(self.audio) if self.audio is not None else None
        discarded_cpu = copy_tensor(self.has_discarded) if self.has_discarded is not None else None
        return HaruStreamingAudioSnapshot(
            audio=audio_cpu,
            active_rows=self.active_rows,
            num_reqs=self.num_reqs,
            sample_rate=self.sample_rate,
            has_discarded=discarded_cpu,
        )

    def get_output(self) -> list[dict[str, torch.Tensor] | None]:
        if self.has_discarded is not None and bool(self.has_discarded.item()):
            raise RuntimeError("the engine discarded a sampled Haru frame")
        out: list[dict[str, torch.Tensor] | None] = [None] * self.num_reqs
        if self.audio is None:
            return out
        for pos, row_idx in enumerate(self.active_rows):
            out[row_idx] = {
                "model_outputs": self.audio[pos],
                "sr": self.sample_rate,
            }
        return out


class HaruModelState(OmniMambaHybridModelState):
    model: HaruForConditionalGeneration

    def run_preprocess(
        self,
        input_batch: InputBatch,
        model_inputs: dict[str, Any],
        req_states: RequestState | None = None,
        mtp_batch_descriptor_dispatcher: Callable[[int], Any] | None = None,
    ) -> None:
        del mtp_batch_descriptor_dispatcher
        self._preprocess_error = None
        if not self.model.runtime.use_gpu_fast_path:
            self.model.runtime.begin_step()
            super().run_preprocess(input_batch, model_inputs, req_states, None)
            return

        input_ids = model_inputs.get("input_ids")
        if input_ids is None:
            input_ids = input_batch.input_ids
        embeds = model_inputs.get("inputs_embeds")
        if embeds is None:
            hidden_size = int(self.model.haru_config.hidden_size)
            dtype = self.model.model_audio_proj.fc1.weight.dtype
            embeds = torch.empty((input_batch.num_tokens, hidden_size), device=input_ids.device, dtype=dtype)
            model_inputs["inputs_embeds"] = embeds

        num_reqs = int(input_batch.num_reqs)
        req_indices = np.asarray(input_batch.idx_mapping_np[:num_reqs]).tolist()
        starts = np.asarray(input_batch.query_start_loc_np[:num_reqs]).tolist()
        spans = np.asarray(input_batch.num_scheduled_tokens[:num_reqs]).tolist()
        req_ids: list[str] = []
        computed_list: list[int] = []
        prompt_lens: list[int] = []
        infos: list[dict[str, Any]] = []

        for i, req_idx in enumerate(req_indices):
            buf = self.intermediate_buffer.buffers[req_idx]
            req_id = str(buf.get("req_id", input_batch.req_ids[i])) if buf else str(input_batch.req_ids[i])
            if is_warmup_request(req_id):
                req_ids.append(req_id)
                computed_list.append(0)
                prompt_lens.append(spans[i])
                infos.append({})
                continue
            prompt_len = None
            computed = None
            if req_states is not None:
                prompt_len = self._get_req_state_value(getattr(req_states, "prompt_len", None), req_idx)
                num_comp_field = getattr(req_states, "num_computed_tokens_np", None)
                if num_comp_field is None:
                    num_comp_field = getattr(req_states, "num_computed_tokens", None)
                computed = self._get_req_state_value(num_comp_field, req_idx)
            if computed is None:
                computed = self._get_input_batch_num_computed(input_batch, req_idx, i)
            req_ids.append(req_id)
            computed_list.append(int(computed or 0))
            prompt_lens.append(int(prompt_len) if prompt_len is not None else int(computed or 0) + spans[i])
            infos.append(buf if isinstance(buf, dict) else {})

        self.model.runtime.preprocess_batch_rows(
            req_ids=req_ids,
            starts=starts,
            spans=spans,
            computed_list=computed_list,
            prompt_lens=prompt_lens,
            infos=infos,
            input_ids=input_ids,
            embeds=embeds,
        )

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = super().compute_sample_logits(hidden_states)
        if self.model.runtime.has_rows:
            return self.model.runtime.adjust_logits(hidden_states, logits)
        return logits

    def custom_sampler(self, sampler: Sampler) -> tuple[HaruSampler, None]:
        return HaruSampler(sampler, self.model.runtime), None

    def on_request_preempted(self, req_id: str, req_index: int) -> None:
        super().on_request_preempted(req_id, req_index)
        self.model.runtime.release({req_id})

    def on_request_parked(self, req_id: str, req_index: int) -> None:
        """Keep the conversation: the next audio frame resumes it with its KV state."""
        super().on_request_preempted(req_id, req_index)

    # Note: do NOT release HaruRuntime conversations in remove_request().
    # Resumable duplex requests release their MRv2 runner slot between frames
    # (lifecycle.release_req_ids) while keeping KV/Mamba cache and conversation
    # state alive; true teardown arrives via on_requests_finished / on_request_preempted.

    def prepare_streaming_audio_output(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
        outputs: dict[str, Any],
    ) -> HaruStreamingAudioSnapshot | None:
        del input_batch, req_states
        if not outputs or "_haru_active_rows" not in outputs:
            return None
        return HaruStreamingAudioSnapshot(
            audio=outputs.get("_haru_gpu_audio"),
            active_rows=outputs["_haru_active_rows"],
            num_reqs=int(outputs["_haru_num_reqs"]),
            sample_rate=outputs["_haru_sr"],
            has_discarded=outputs.get("_haru_has_discarded"),
        )


class HaruSampler(OmniSampler):
    def __init__(self, base_sampler: Sampler, runtime: HaruRuntime) -> None:
        super().__init__(base_sampler)
        self.runtime = runtime

    def sample_step(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
        grammar_output: GrammarOutput | None,
        standard_sample: StandardSample,
    ) -> OmniSamplingOutput:
        result = super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        if not self.runtime.has_rows:
            return result

        if self.runtime.use_gpu_fast_path:
            # Zero GPU->CPU sync: sampled_token_ids stays on GPU, audio copied asynchronously via copy_stream.
            audio_gpu, active_rows, has_discarded = self.runtime.finish_step_gpu(
                input_batch.req_ids,
                result.sampler_output.sampled_token_ids,
                result.num_sampled,
            )
            result.multimodal_outputs = {
                "_haru_gpu_audio": audio_gpu,
                "_haru_active_rows": active_rows,
                "_haru_num_reqs": len(input_batch.req_ids),
                "_haru_sr": self.runtime._sr_cpu,
                "_haru_has_discarded": has_discarded,
            }
            result.include_hidden_states = False
            result.owns_multimodal_outputs = True
            return result

        # CPU / fallback path
        tokens = result.sampler_output.sampled_token_ids[:, 0].masked_fill(result.num_sampled == 0, -1).tolist()
        invalid_rows = [row for row, token in enumerate(tokens) if token == -1]
        self.runtime.record_sampled([[] if token == -1 else [token] for token in tokens])
        result.multimodal_outputs = self.runtime.finish_step(input_batch.req_ids, invalid_rows)
        result.include_hidden_states = False
        result.owns_multimodal_outputs = True
        return result
