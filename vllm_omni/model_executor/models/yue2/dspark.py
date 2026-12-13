# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""YuE2 semantic proposal and verification distributions for MRv2."""

import torch
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .yue2 import CODEC_OFFSET, CODEC_SIZE, MUSIC_END, PHASE_VOCAB, SEMANTIC_SAMPLING, _sampling_scores

_END = CODEC_OFFSET + CODEC_SIZE
_WINDOW = SEMANTIC_SAMPLING["penalty_window"]


def semantic_logits(logits, history, generated, vocab_size, dtype, limits=None):
    """Map the contiguous reduced head to the target IDs used by rejection sampling."""
    vocab = PHASE_VOCAB["semantic"]
    if logits.shape[-1] == vocab.num_cols:
        full = logits.new_full((len(logits), vocab_size), -torch.inf)
        full[:, MUSIC_END:_END] = logits
        logits = full
    cols = history.long() - MUSIC_END
    cols = torch.where((cols >= 0) & (cols < vocab.num_cols), cols, vocab.num_cols)
    preset = SEMANTIC_SAMPLING
    scores, bad = _sampling_scores(
        logits,
        vocab,
        preset["temperature"],
        preset["top_p"],
        preset["top_k"],
        preset["repetition_penalty"],
        cols,
        generated < preset["min_tokens"],
    )
    if limits is not None:
        torch._assert_async(~bad.any(), "invalid YuE2 verification distribution")
        force = generated >= limits
        scores.masked_fill_(force[:, None], -torch.inf)
        scores[:, 0].masked_fill_(force, 0.0)
    output = logits.new_full((len(logits), vocab_size), -torch.inf, dtype=dtype)
    output[:, MUSIC_END:_END] = scores
    return output


class Yue2DSparkSpeculator(DSparkSpeculator):
    """K=2. The second prediction sees the first draft in its penalty window."""

    def __init__(self, vllm_config, device, req_states):
        super().__init__(vllm_config, device)
        self._token_table = req_states.all_token_ids.gpu
        # prompt_len.gpu rotates through a UVA pool. A captured graph needs
        # a stable address, refreshed when the runner reuses a request slot.
        self._prompt_lengths = torch.zeros(req_states.max_num_reqs, dtype=torch.int32, device=device)
        self._delta = torch.arange(_WINDOW, device=device)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        self._prompt_lengths[req_index] = new_req_data.prompt_len

    def _sample_logits(self, logits, idx_map, sample_pos, step, bias=None):
        cache = self.draft_logits
        assert cache is not None
        if bias is not None:
            logits = (logits.float() + bias.float()).to(logits.dtype)
        rows = idx_map.long().clamp_min(0)
        pos = sample_pos - 1
        offsets = pos.long()[:, None] - self._delta
        history = self._token_table[rows[:, None], offsets.clamp(0, self._token_table.shape[1] - 1)]
        if step == 1:
            history[:, 0] = self.draft_tokens[: len(logits), 0]
        prompt = self._prompt_lengths[rows]
        history.masked_fill_(offsets < prompt[:, None], -1)
        scores = semantic_logits(logits, history, sample_pos - prompt, cache.values.shape[-1], cache.values.dtype)
        return gumbel_sample(
            scores,
            idx_map,
            self.temperature,
            self.seeds,
            pos,
            apply_temperature=False,
            is_drafting=True,
            logits_cache=cache.values,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=cache.row_mapping,
        )
