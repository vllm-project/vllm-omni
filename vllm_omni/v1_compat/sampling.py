# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compat shims for the retired V1 sampling stack (``vllm.v1.sample.*``).

Upstream removed ``vllm/v1/sample/metadata.py``, ``vllm/v1/sample/sampler.py``
and the ``TopKTopPSampler`` class at aac1b2a4f3 ("[Core] Remove Model Runner
V1", #63373; present at pin eff4de9be3). Sampling is now runner-owned: the
MRv2 ``Sampler`` (``vllm/v1/worker/gpu/sample/sampler.py``) requires engine
state (vllm_config / max_num_reqs / vocab_size / device / req_states) and
cannot be constructed standalone the way the old ``Sampler()`` was.

Omni models that still expose the retired ``sample(logits,
sampling_metadata)`` contract import from here instead of the removed
``vllm.v1.sample`` paths, so their logic and direct callers keep working on
this pin. These paths are retired at runtime (the MRv2 runner never calls
``model.sample``); committed tests skip the V1 contract via
``pytest.importorskip("vllm.v1.sample.sampler")``.

Origin: ``vllm/v1/sample/{metadata,sampler,ops/bad_words,ops/penalties}.py``
and the native sampling helpers of ``vllm/v1/sample/ops/topk_topp_sampler.py``
@ aac1b2a4f3~1. Deviations: ``TopKTopPSampler`` is replaced by the
still-existing ``apply_top_k_top_p`` plus the vendored exponential-noise
sampling helpers; logprobs use plain ``log_softmax``/``topk`` (the removed
``batched_count_greater_than`` op is replaced by a comparison); the
``LogitsProcessors`` / ``ThinkingBudgetStateHolder`` annotations are kept under
``TYPE_CHECKING``; ``sampling_metadata=None`` and metadata without the V1
``logitsprocs`` attribute degrade to plain argmax.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from vllm.model_executor.layers.utils import apply_penalties
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    PIN_MEMORY,
    TORCH_DTYPE_TO_NUMPY_DTYPE,
    make_ndarray_with_pad,
)
from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from vllm.v1.sample.ops.topk_topp_sampler import (
    apply_top_k_top_p,
    apply_top_k_top_p_pytorch,
)

if TYPE_CHECKING:
    from vllm.config.model import LogprobsMode

    class LogitsProcessors:  # noqa: D101 - structural stand-in, see below
        """Structural stand-in for the retired V1 ``LogitsProcessors`` manager."""

        argmax_invariant: list[Any]
        non_argmax_invariant: list[Any]

    class ThinkingBudgetStateHolder:  # noqa: D101 - structural stand-in
        """Structural stand-in for the retired thinking-budget holder."""

        def has_tracked_requests(self) -> bool: ...


_SAMPLING_EPS = 1e-5
_SMALLEST_LOGIT = float("-inf")


@dataclass
class SamplingMetadata:
    """Verbatim from the retired ``vllm.v1.sample.metadata``."""

    temperature: torch.Tensor | None
    all_greedy: bool
    all_random: bool

    top_p: torch.Tensor | None
    top_k: torch.Tensor | None

    generators: dict[int, torch.Generator]

    # None means no logprobs, 0 means sampled token logprobs only
    max_num_logprobs: int | None

    no_penalties: bool
    prompt_token_ids: torch.Tensor | None
    frequency_penalties: torch.Tensor
    presence_penalties: torch.Tensor
    repetition_penalties: torch.Tensor

    output_token_ids: list[list[int]]

    # `allowed_token_ids_mask` is a 2D bool tensor of shape (max batch size,
    # vocab size).
    allowed_token_ids_mask: torch.Tensor | None

    # req_index -> bad_words_token_ids
    bad_words_token_ids: dict[int, list[list[int]]]

    # Loaded logits processors
    logitsprocs: LogitsProcessors

    # Specific token IDs to compute logprobs for (more efficient than full vocab)
    # When set, logprobs are computed only for these token IDs using gather
    # req_index -> list of token IDs to get logprobs for
    logprob_token_ids: dict[int, list[int]] | None = None

    # Speculative token ids
    spec_token_ids: list[list[int]] | None = None
    # When non-None, use ``holder.has_tracked_requests()`` to see if this batch applies
    # thinking-token-budget logits (holder may exist with an empty tracking set).
    thinking_budget_state_holder: ThinkingBudgetStateHolder | None = None


# ---------------------------------------------------------------------------
# Vendored V1 ops (aac1b2a4f3~1: vllm/v1/sample/ops/{bad_words,penalties}.py)
# and the native sampling helpers of vllm/v1/sample/ops/topk_topp_sampler.py.
# ---------------------------------------------------------------------------


def _apply_bad_words_single_batch(
    logits: torch.Tensor,
    bad_words_token_ids: list[list[int]],
    past_tokens_ids: list[int],
) -> None:
    for bad_word_ids in bad_words_token_ids:
        if len(bad_word_ids) > len(past_tokens_ids) + 1:
            continue

        prefix_length = len(bad_word_ids) - 1
        last_token_id = bad_word_ids[-1]
        actual_prefix = past_tokens_ids[-prefix_length:] if prefix_length > 0 else []
        expected_prefix = bad_word_ids[:prefix_length]

        assert len(actual_prefix) == len(expected_prefix)

        if actual_prefix == expected_prefix:
            # Assign to slice to avoid cpu->gpu sync.
            logits[last_token_id : last_token_id + 1] = _SMALLEST_LOGIT


def apply_bad_words(
    logits: torch.Tensor,
    bad_words_token_ids: dict[int, list[list[int]]],
    past_tokens_ids: list[list[int]],
) -> None:
    for i, bad_words_ids in bad_words_token_ids.items():
        _apply_bad_words_single_batch(logits[i], bad_words_ids, past_tokens_ids[i])


def apply_all_penalties(
    logits: torch.Tensor,
    prompt_token_ids: torch.Tensor,
    presence_penalties: torch.Tensor,
    frequency_penalties: torch.Tensor,
    repetition_penalties: torch.Tensor,
    output_token_ids: list[list[int]],
) -> torch.Tensor:
    """Applies presence, frequency and repetition penalties to the logits."""
    _, vocab_size = logits.shape
    output_tokens_t = _convert_to_tensors(output_token_ids, vocab_size, logits.device)

    # In the async scheduling case, rows that won't have penalties applied may contain
    # -1 placeholder token ids. We must replace these with valid token ids so that the
    # scatter done in apply_penalties is valid.
    output_tokens_t.masked_fill_(output_tokens_t == -1, vocab_size)

    return apply_penalties(
        logits,
        prompt_token_ids,
        output_tokens_t,
        presence_penalties,
        frequency_penalties,
        repetition_penalties,
    )


def make_tensor_with_pad(
    x: list[list[Any]],
    pad: Any,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype,
    pin_memory: bool = False,
) -> torch.Tensor:
    """Make a padded tensor from 2D inputs.

    Vendored from the retired ``vllm.utils.torch_utils.make_tensor_with_pad``
    (removed upstream together with the V1 stack); ``make_ndarray_with_pad``
    still exists at this pin and is the actual implementation.

    The padding is applied to the end of each inner list until it reaches
    ``max_len``.
    """
    np_dtype = TORCH_DTYPE_TO_NUMPY_DTYPE[dtype]
    padded_x = make_ndarray_with_pad(x, pad, np_dtype)

    tensor = torch.from_numpy(padded_x).to(device)
    if pin_memory:
        tensor = tensor.pin_memory()

    return tensor


def _convert_to_tensors(output_token_ids: list[list[int]], vocab_size: int, device: torch.device) -> torch.Tensor:
    """Convert the different list data structures to tensors."""
    output_tokens_tensor = make_tensor_with_pad(
        output_token_ids,
        # Use the value of vocab_size as a pad since we don't have a
        # token_id of this value.
        pad=vocab_size,
        device="cpu",
        dtype=torch.int64,
        pin_memory=PIN_MEMORY,
    )
    return output_tokens_tensor.to(device, non_blocking=True)


def empty_exponential_noise_like(probs: torch.Tensor, use_fp64_gumbel: bool) -> torch.Tensor:
    dtype = torch.float64 if use_fp64_gumbel else probs.dtype
    return torch.empty(probs.shape, dtype=dtype, device=probs.device)


def sample_with_exponential_noise(probs: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    if q.dtype == probs.dtype:
        scores = probs.div_(q)
    else:
        scores = q.reciprocal_()
        scores.mul_(probs)
    return scores.argmax(dim=-1).view(-1)


def random_sample(
    probs: torch.Tensor,
    generators: dict[int, torch.Generator],
    use_fp64_gumbel: bool = False,
) -> torch.Tensor:
    """Randomly sample from the probabilities.

    We use this function instead of torch.multinomial because torch.multinomial
    causes CPU-GPU synchronization.
    """
    q = empty_exponential_noise_like(probs, use_fp64_gumbel)
    # NOTE(woosuk): To batch-process the requests without their own seeds,
    # which is the common case, we first assume that every request does
    # not have its own seed. Then, we overwrite the values for the requests
    # that have their own seeds.
    if len(generators) != probs.shape[0]:
        q.exponential_()
    if generators:
        for i, generator in generators.items():
            q[i].exponential_(generator=generator)
    return sample_with_exponential_noise(probs, q)


def _token_ranks(logprobs: torch.Tensor, token_logprobs: torch.Tensor) -> torch.Tensor:
    """Count of logits greater than or equal to each token's logprob.

    Replacement for the removed ``batched_count_greater_than`` op
    (``(x >= values).sum(-1)``, shape ``(batch_size,)``).
    """
    return (logprobs >= token_logprobs).sum(dim=-1).to(torch.int64)


# ---------------------------------------------------------------------------
# Compat Sampler (aac1b2a4f3~1: vllm/v1/sample/sampler.py)
# ---------------------------------------------------------------------------


class Sampler(nn.Module):
    """A layer that samples the next tokens from the model's outputs.

    Faithful port of the retired V1 sampler with the following steps in
    order:

    1. If logprobs are requested: compute raw logprobs / logits.
    2. Convert logits to float32.
    3. Apply allowed token ids whitelist.
    4. Apply bad words exclusion.
    5. Apply logit processors which are not argmax-invariant.
    6. Apply penalties (repetition, frequency, presence).
    7. Sample the next tokens (greedy for temperature < eps; temperature,
       top-k/top-p and exponential-noise sampling otherwise).
    8. Gather the logprobs of the top ``max_num_logprobs`` and sampled token
       (if requested).
    9. Return the final ``SamplerOutput``.

    Differences from the retired original: ``logitsprocs`` and the thinking
    budget holder are consulted defensively (missing attributes are skipped),
    and ``sampling_metadata=None`` degrades to a plain argmax so retired
    fallback paths that are called without metadata stay functional.
    """

    def __init__(
        self,
        logprobs_mode: LogprobsMode = "raw_logprobs",
        use_fp64_gumbel: bool = False,
    ) -> None:
        super().__init__()
        self.logprobs_mode = logprobs_mode
        self.use_fp64_gumbel = use_fp64_gumbel
        self.pin_memory = PIN_MEMORY

    def forward(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata | None,
        predict_bonus_token: bool = False,
        logprobs_mode_override: LogprobsMode | None = None,
    ) -> SamplerOutput:
        if sampling_metadata is None:
            # Retired fallback paths may be invoked without metadata (the MRv2
            # runner no longer builds V1 metadata); produce a valid argmax
            # result so callers get the old SamplerOutput contract.
            return SamplerOutput(
                sampled_token_ids=self.greedy_sample(logits).long().unsqueeze(-1),
                logprobs_tensors=None,
            )

        logprobs_mode = logprobs_mode_override or self.logprobs_mode
        # NOTE(woosuk): Use the original logits (before any penalties or
        # temperature scaling) for the top-k logprobs.
        num_logprobs = sampling_metadata.max_num_logprobs
        raw_logprobs: torch.Tensor | None = None
        if num_logprobs is not None or sampling_metadata.logprob_token_ids:
            if logprobs_mode == "raw_logprobs":
                raw_logprobs = self.compute_logprobs(logits)
            elif logprobs_mode == "raw_logits":
                if logits.dtype == torch.float32:
                    raw_logprobs = logits.clone()
                else:
                    raw_logprobs = logits.to(torch.float32)

        # Use float32 for the logits.
        logits = logits.to(torch.float32)

        logits = self.apply_logits_processors(logits, sampling_metadata, predict_bonus_token)
        # Sample the next token.
        sampled, processed_logprobs = self.sample(logits, sampling_metadata)
        if processed_logprobs is not None:
            raw_logprobs = processed_logprobs
        sampled = sampled.long()

        # Handle logprob_token_ids if specified (generative_scoring API).
        logprob_token_ids_tensors = None
        if sampling_metadata.logprob_token_ids:
            assert raw_logprobs is not None
            logprob_token_ids_tensors = self.gather_specific_token_logprobs(
                raw_logprobs, sampling_metadata.logprob_token_ids, sampled
            )

        if num_logprobs is None:
            logprobs_tensors = logprob_token_ids_tensors
        elif num_logprobs == -1:
            # Return the full unsorted and unranked logprobs.
            logprobs_tensors = LogprobsTensors(torch.empty(0), raw_logprobs, torch.empty(0))
        else:
            # Gather the logprobs and ranks of the topk and sampled token.
            logprobs_tensors = self.gather_logprobs(raw_logprobs, num_logprobs, token_ids=sampled)

        # If we have both num_logprobs and logprob_token_ids, prefer
        # logprob_token_ids as it's more specific
        if logprob_token_ids_tensors is not None and num_logprobs is not None:
            logprobs_tensors = logprob_token_ids_tensors

        # Use int32 to reduce the tensor size.
        sampled = sampled.to(torch.int32)

        return SamplerOutput(
            sampled_token_ids=sampled.unsqueeze(-1),
            logprobs_tensors=logprobs_tensors,
        )

    def gather_specific_token_logprobs(
        self,
        logprobs: torch.Tensor,
        logprob_token_ids: dict[int, list[int]],
        sampled: torch.Tensor,
    ) -> LogprobsTensors | None:
        """Gather logprobs for specific token IDs requested per request."""
        if not logprob_token_ids:
            return None

        batch_size = logprobs.shape[0]
        device = logprobs.device

        # Find max number of tokens across all requests
        max_num_tokens = max(len(tids) for tids in logprob_token_ids.values())
        pin = self.pin_memory

        # Build the padded token_ids and valid_mask matrices on pinned CPU,
        # then upload non-blocking.
        token_ids_cpu = torch.zeros(batch_size, max_num_tokens + 1, dtype=torch.int64, pin_memory=pin)
        valid_mask_cpu = torch.zeros(batch_size, max_num_tokens + 1, dtype=torch.bool, pin_memory=pin)
        valid_mask_cpu[:, 0] = True  # Sampled token is always valid
        for req_idx, token_ids in logprob_token_ids.items():
            num_tokens = len(token_ids)
            token_ids_cpu[req_idx, 1 : num_tokens + 1] = torch.as_tensor(token_ids, dtype=torch.int64)
            valid_mask_cpu[req_idx, 1 : num_tokens + 1] = True

        token_ids_tensor = token_ids_cpu.to(device, non_blocking=True)
        valid_mask = valid_mask_cpu.to(device, non_blocking=True)
        # Sampled token in column 0 — fill on-device from the sampled GPU
        # tensor so we don't need to D2H + re-upload.
        token_ids_tensor[:, 0] = sampled

        # Gather logprobs at the requested token ids.
        gathered_logprobs = logprobs.gather(-1, token_ids_tensor)

        # Mask invalid (padded) positions with -inf
        gathered_logprobs = gathered_logprobs.masked_fill(~valid_mask, float("-inf"))

        # Compute ranks for the sampled token. log_softmax is monotonic w.r.t.
        # the original logits, so ranks computed from logprobs are equivalent.
        sampled_logprobs = logprobs.gather(-1, sampled.unsqueeze(-1))
        token_ranks = _token_ranks(logprobs, sampled_logprobs)

        return LogprobsTensors(
            logprob_token_ids=token_ids_tensor.to(torch.int32),
            logprobs=gathered_logprobs,
            selected_token_ranks=token_ranks,
        )

    @staticmethod
    def apply_temperature(
        logits: torch.Tensor,
        temp: torch.Tensor,
        all_random: bool,
    ) -> torch.Tensor:
        # Use in-place division to avoid creating a new tensor.
        # Avoid division by zero if there are greedy requests.
        if not all_random:
            temp = torch.where(temp < _SAMPLING_EPS, 1.0, temp)
        return logits.div_(temp.unsqueeze(dim=1))

    @staticmethod
    def greedy_sample(logits: torch.Tensor) -> torch.Tensor:
        if current_platform.is_cpu():
            return torch.ops._C.greedy_argmax(logits)
        return logits.argmax(dim=-1).view(-1)

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        logprobs_mode_override: LogprobsMode | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Sample logits based on sampling metadata.

        The various logits processing functions called in this method
        may update the logits tensor in-place.
        """
        logprobs_mode = logprobs_mode_override or self.logprobs_mode
        assert not (sampling_metadata.all_greedy and sampling_metadata.all_random)
        if sampling_metadata.all_random:
            greedy_sampled = None
        else:
            greedy_sampled = self.greedy_sample(logits)
            if sampling_metadata.all_greedy:
                processed_logprobs = None
                if sampling_metadata.max_num_logprobs is not None or sampling_metadata.logprob_token_ids:
                    if logprobs_mode == "processed_logits":
                        processed_logprobs = logits
                    elif logprobs_mode == "processed_logprobs":
                        processed_logprobs = self.compute_logprobs(logits)
                return greedy_sampled, processed_logprobs

        assert sampling_metadata.temperature is not None

        # Apply temperature.
        logits = self.apply_temperature(logits, sampling_metadata.temperature, sampling_metadata.all_random)

        # Apply logits processors that only apply to random sampling
        # (argmax invariant)
        logitsprocs = getattr(sampling_metadata, "logitsprocs", None)
        if logitsprocs is not None:
            for processor in logitsprocs.argmax_invariant:
                logits = processor.apply(logits)

        # Apply top_k and/or top_p, then sample.
        random_sampled, processed_logprobs = self._topk_topp_sample(logits, sampling_metadata, logprobs_mode)

        if greedy_sampled is None:
            return random_sampled, processed_logprobs

        sampled = torch.where(
            sampling_metadata.temperature < _SAMPLING_EPS,
            greedy_sampled,
            random_sampled,
            out=greedy_sampled,  # Reuse tensor
        )
        return sampled, processed_logprobs

    def _topk_topp_sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        logprobs_mode: LogprobsMode,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Native port of the retired ``TopKTopPSampler.forward_native``."""
        # The retired original dispatched to the native implementation on
        # CPU/other platforms and Triton on CUDA; the surviving
        # ``apply_top_k_top_p`` goes straight to Triton, so route manually.
        if logits.is_cuda:
            logits = apply_top_k_top_p(logits, sampling_metadata.top_k, sampling_metadata.top_p)
        else:
            logits = apply_top_k_top_p_pytorch(logits, sampling_metadata.top_k, sampling_metadata.top_p)
        logits_to_return = None
        if logprobs_mode == "processed_logits":
            logits_to_return = logits
        elif logprobs_mode == "processed_logprobs":
            logits_to_return = logits.log_softmax(dim=-1, dtype=torch.float32)
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        return (
            random_sample(
                probs,
                sampling_metadata.generators,
                self.use_fp64_gumbel,
            ),
            logits_to_return,
        )

    @staticmethod
    def compute_logprobs(logits: torch.Tensor) -> torch.Tensor:
        return logits.log_softmax(dim=-1, dtype=torch.float32)

    def gather_logprobs(
        self,
        logprobs: torch.Tensor,
        num_logprobs: int,
        token_ids: torch.Tensor,
    ) -> LogprobsTensors:
        """Gather logprobs for topk and sampled/prompt token.

        Args:
          logprobs: (num tokens) x (vocab) tensor
          num_logprobs: maximum number of logprobs to
                        retain per token
          token_ids: prompt tokens (if prompt logprobs)
                     or sampled tokens (if sampled
                     logprobs); 1D token ID tensor
                     with (num tokens) elements
                     Must be int64.

        Returns:
          Top-k int indices tensor, (num tokens) x (num_logprobs + 1)
          Top-k float logprobs tensor, (num tokens) x (num_logprobs + 1)
          Sampled token rank tensor, (num tokens)

        """
        assert token_ids.dtype == torch.int64
        # Find the topK values.
        topk_logprobs, topk_indices = torch.topk(logprobs, num_logprobs, dim=-1)

        # Get with the logprob of the prompt or sampled token.
        token_ids = token_ids.unsqueeze(-1)
        token_logprobs = logprobs.gather(-1, token_ids)

        # Compute the ranks of the actual token.
        token_ranks = _token_ranks(logprobs, token_logprobs)

        # Concatenate together with the topk.
        indices = torch.cat((token_ids, topk_indices), dim=1)
        logprobs = torch.cat((token_logprobs, topk_logprobs), dim=1)

        # Use int32 to reduce the tensor size.
        indices = indices.to(torch.int32)

        return LogprobsTensors(indices, logprobs, token_ranks)

    @staticmethod
    def _combine_outputs_with_spec_tokens(
        output_token_ids: list[list[int]],
        spec_token_ids: list[list[int]] | None = None,
    ) -> list[list[int]]:
        if spec_token_ids is None:
            return output_token_ids

        return [[*out, *spec] if spec else out for out, spec in zip(output_token_ids, spec_token_ids)]

    def apply_logits_processors(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        predict_bonus_token: bool = False,
    ) -> torch.Tensor:
        bad_words_token_ids = sampling_metadata.bad_words_token_ids
        any_penalties_or_bad_words = bool(bad_words_token_ids) or not sampling_metadata.no_penalties
        output_token_ids = sampling_metadata.output_token_ids
        if predict_bonus_token and any_penalties_or_bad_words:
            # Combine base outputs with spec tokens when speculative decoding
            # is enabled.
            output_token_ids = self._combine_outputs_with_spec_tokens(
                output_token_ids,
                sampling_metadata.spec_token_ids,
            )

        # Apply allowed token ids.
        if sampling_metadata.allowed_token_ids_mask is not None:
            logits.masked_fill_(sampling_metadata.allowed_token_ids_mask, float("-inf"))

        # Apply bad words exclusion.
        if bad_words_token_ids:
            apply_bad_words(logits, bad_words_token_ids, output_token_ids)

        # Apply logits processors which can impact greedy sampling.
        logitsprocs = getattr(sampling_metadata, "logitsprocs", None)
        if logitsprocs is not None:
            for processor in logitsprocs.non_argmax_invariant:
                logits = processor.apply(logits)

        # Apply penalties (e.g., freq_penalties).
        logits = self.apply_penalties(logits, sampling_metadata, output_token_ids)
        holder = getattr(sampling_metadata, "thinking_budget_state_holder", None)
        if holder is not None and holder.has_tracked_requests():
            # Committed outputs only; spec drafts live in ``spec_token_ids``.
            holder.update_state(
                sampling_metadata.output_token_ids,
                sampling_metadata.spec_token_ids,
                repeat_indices=None,
            )
        return logits

    @staticmethod
    def apply_penalties(
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        output_token_ids: list[list[int]],
    ) -> torch.Tensor:
        if sampling_metadata.no_penalties:
            return logits

        if sampling_metadata.prompt_token_ids is None:
            # Deviation from the retired original (which asserted non-None):
            # retired-path callers may build partial metadata; degrade to
            # no penalties instead of crashing.
            return logits

        return apply_all_penalties(
            logits,
            sampling_metadata.prompt_token_ids,
            sampling_metadata.presence_penalties,
            sampling_metadata.frequency_penalties,
            sampling_metadata.repetition_penalties,
            output_token_ids,
        )
