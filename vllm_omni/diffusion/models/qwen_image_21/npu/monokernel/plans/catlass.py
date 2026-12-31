# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned packed weights, request-owned RoPE and scratch."""

from functools import partial
from pathlib import Path

import torch

from vllm_omni.platforms.npu.monokernel.runtime import device_config, load_library

from ..bf16.binding import HIDDEN, DecodePlan, supports_length
from ..weights import BlockWeights


def default_library(arch: str) -> Path:
    from vllm_omni.platforms.npu.monokernel.build import ensure_library

    return ensure_library("qwen_image_21:bf16", arch)


class CatlassExecutor:
    def __init__(self, library=None, *, precision="bf16", chunk_sizes=None):
        if precision != "bf16":
            raise NotImplementedError(f"Qwen-Image-2.1 CATLASS supports BF16 only, got {precision!r}")
        self.library = library
        self._custom_chunks = chunk_sizes is not None
        self.weights = None

    @staticmethod
    def _supports_prefill(parallel) -> bool:
        return parallel.sequence_parallel_size == 1 or (
            parallel.ulysses_degree == parallel.sequence_parallel_size
            and parallel.ring_degree == 1
            and parallel.ulysses_mode == "strict"
        )

    def require_library(self, parallel) -> None:
        """Fail together at model construction before any rank enters inference."""
        error = None
        try:
            arch, _ = device_config(torch.npu.current_device())
            if self.library is None:
                self.library = default_library(arch)
            library = load_library(Path(self.library).resolve(strict=True), arch)
            symbols = ["q21_plan_v2", "q21_launch_pre_v2", "q21_launch_fa_v2", "q21_launch_post_v2"]
            if parallel.sequence_parallel_size > 1:
                symbols.append("q21_launch_sp_v2")
            if self._supports_prefill(parallel):
                symbols.append("q21_launch_prefill_v2")
            for symbol in symbols:
                getattr(library, symbol)
        except (OSError, AttributeError, RuntimeError, ValueError) as exc:
            error = exc

        if not self._all_ranks(parallel, error is None):
            reason = str(error) if error is not None else "another worker failed its device or library check"
            raise RuntimeError(
                f"Qwen-Image-2.1 MonoKernel unavailable: {reason}. "
                "For a supported device, source CANN and run "
                "'vllm-omni-build-monokernel qwen_image_21:bf16', then restart all workers. "
                "To use regular inference, omit --monokernel and monokernel_plan."
            ) from error

    @staticmethod
    def _all_ranks(parallel, available):
        if parallel.sequence_parallel_size == 1:
            return available
        import torch.distributed as dist

        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        sp = get_sp_group()
        flag = torch.tensor([int(available)], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=sp.cpu_group)
        return bool(flag.item())

    def invalidate(self) -> None:
        self.weights = None

    def plan(self, parallel, x, metadata, prefix_len, *, prefill=False, has_lora=False):
        mode = self._select(parallel, x, metadata, prefix_len, prefill=prefill, has_lora=has_lora)
        if mode == "prefill":
            return partial(self._run_prefill, prefix_len)
        return None if mode is None else partial(self._run, mode)

    def _select(self, parallel, x, metadata, prefix_len, *, prefill=False, has_lora=False):
        if has_lora:
            self.weights = None
            return None
        if (
            x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.shape[0] != 1
            or x.shape[2] != HIDDEN
            or not supports_length(x.shape[1], 0 if prefill else prefix_len)
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
        ):
            return None
        if prefill:
            # Prefill already contains the prefix. Do not count it twice.
            if self._supports_prefill(parallel) and isinstance(prefix_len, int) and 0 <= prefix_len < x.shape[1]:
                return "prefill"
            return None
        if parallel.sequence_parallel_size == 1:
            return "single" if metadata is None else None
        peers = parallel.ulysses_degree
        if (
            metadata is not None
            or parallel.ring_degree > 1
            or parallel.ulysses_mode != "strict"
            or getattr(parallel, "ulysses_a2a_backend", "auto") == "copy_engine"
            or peers not in (2, 4)
            or self._custom_chunks
            or parallel.ulysses_overlap_chunks != 0
        ):
            return "bridge"
        return "packed"

    def _prepare(self, blocks, freqs):
        if self.weights is None:
            self.weights = [BlockWeights.from_block(block).pack() for block in blocks]
        return freqs.squeeze(0) if freqs.ndim == 3 else freqs

    def _run_prefill(self, prefix_len, blocks, x, freqs, modulation, cache, branch, metadata, geometry, parallel):
        from ..bf16.prefill import PrefillPlan

        # Joint scratch is used once. Only prefix KV and packed weights persist.
        plan = PrefillPlan(self.library, self._prepare(blocks, freqs), prefix_len)
        return plan(
            x, blocks, self.weights, modulation, cache, branch, metadata, ulysses=parallel.sequence_parallel_size > 1
        )

    def _run(self, mode, blocks, x, freqs, modulation, cache, branch, metadata, geometry, parallel):
        prefixes = [(entry[branch]["key"], entry[branch]["value"]) for entry in cache]
        p = prefixes[0][0].shape[1]
        freqs = self._prepare(blocks, freqs)
        key = (mode, p, x.shape[1], torch.npu.current_stream(x.device))
        cached = geometry.get("catlass") if geometry is not None else None
        if cached is not None and cached[0] == key:
            plan = cached[1]
        else:
            if mode == "single":
                plan = DecodePlan(self.library, freqs, p)
            else:
                from ..usp import SequencePlan

                plan = SequencePlan(self.library, freqs, p, mode=mode, peers=parallel.ulysses_degree)
            if geometry is not None:
                geometry["catlass"] = (key, plan)
        if mode == "single":
            for w, (k, v) in zip(self.weights, prefixes, strict=True):
                x = plan(x, w, modulation, k, v)
            return x
        return plan(x, blocks, self.weights, modulation, prefixes, metadata)
