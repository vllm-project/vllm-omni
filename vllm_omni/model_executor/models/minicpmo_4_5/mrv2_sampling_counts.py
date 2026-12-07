# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Sampled/rejected row counts shared by MiniCPM-o's MRv2 samplers.

vLLM's ``get_num_sampled_and_rejected`` is a Triton kernel launch. Builds
without Triton (Ascend 310P ships no Triton backend) import a plain-function
stub for the kernel, so calling it raises
``TypeError: 'function' object is not subscriptable``.

Both MiniCPM-o samplers need the same counts, so the fallback lives here and
mirrors the kernel's arithmetic with ordinary tensor ops:

* a row whose ``seq_len`` is still below its prompt length is in chunked
  prefill, and the runner discards whatever it sampled;
* otherwise the rejected count is the number of logits on the row minus the
  sampled count.

The Triton path is kept wherever Triton is available, so CUDA behavior is
unchanged.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected


def num_sampled_and_rejected(
    num_sampled: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-row sampled and rejected counts without requiring Triton."""
    if HAS_TRITON:
        return get_num_sampled_and_rejected(
            num_sampled,
            seq_lens,
            cu_num_logits,
            idx_mapping,
            prefill_len,
        )

    num_reqs = idx_mapping.shape[0]
    # Request state (``prefill_len``) is indexed by slot, batch rows by
    # ``idx_mapping``. The kernel gathers through the same mapping.
    chunked = seq_lens[:num_reqs] < prefill_len[idx_mapping[:num_reqs].long()]
    sampled = torch.where(
        chunked,
        torch.zeros_like(num_sampled[:num_reqs]),
        num_sampled[:num_reqs],
    )
    num_logits = (cu_num_logits[1 : num_reqs + 1] - cu_num_logits[:num_reqs]).to(sampled.dtype)
    rejected = torch.where(chunked, torch.zeros_like(num_logits), num_logits - sampled)
    return sampled, rejected
