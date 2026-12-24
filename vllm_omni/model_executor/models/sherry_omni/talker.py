# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Qwen3 Talker with a silent terminal for reasoning-only turns."""

from contextlib import contextmanager

from ..qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration


class SherryTalker(Qwen3OmniMoeForConditionalGeneration):
    mrv2_sampling_needs_runtime_info = True
    _silent_rows = ()

    def talker_preprocess(self, input_ids, input_embeds, **payload):
        if payload.get("meta", {}).get("no_speech"):
            # A decode can be scheduled before the host observes the stop
            # token. Neither phase has text or codec frames to consume.
            if input_embeds is None:
                input_embeds = self.talker.embed_input_ids(input_ids)
            return input_ids, input_embeds.zero_(), {"meta": {"no_speech": True}}
        return super().talker_preprocess(input_ids, input_embeds, **payload)

    @contextmanager
    def mrv2_sampling_context(
        self, *, req_ids, num_output_tokens, runtime_additional_information, num_logits_per_req=None
    ):
        counts = num_logits_per_req or [1] * len(req_ids)
        flags = (
            bool((info or {}).get("meta", {}).get("no_speech"))
            for info, count in zip(runtime_additional_information, counts, strict=True)
            for _ in range(count)
        )
        self._silent_rows = tuple(i for i, silent in enumerate(flags) if silent)
        try:
            yield
        finally:
            self._silent_rows = ()

    def compute_logits(self, hidden_states, sampling_metadata=None):
        logits = super().compute_logits(hidden_states, sampling_metadata)
        if self._silent_rows and logits is not None:
            rows = list(self._silent_rows)
            logits[rows] = -float("inf")
            logits[rows, self.config.talker_config.codec_eos_token_id] = 0
        return logits
