# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned packed weights, request-owned RoPE and scratch."""

from functools import partial
from pathlib import Path

import torch

from vllm_omni.platforms.npu.monokernel.runtime import core_count, load_library

from ..bf16.binding import HEADS, DecodePlan
from ..weights import BlockWeights


class CatlassSplit:
    def __init__(self, library=None, mode="auto", *, precision="bf16"):
        if precision != "bf16":
            raise NotImplementedError(f"Qwen-Image-2.1 fused decode supports BF16 only, got {precision!r}")
        if mode not in ("auto", "split", "bridge", "packed", "overlap"):
            raise ValueError(f"unknown Qwen-Image-2.1 CATLASS mode {mode}")
        self.library = library if library is not None else Path(__file__).parents[1] / "bf16" / "libqwen21_block.so"
        self.mode = mode
        self.weights = None
        self._supported = None

    def require_library(self, parallel) -> None:
        """Fail together at model construction before any rank enters decode."""
        error = None
        try:
            library = load_library(Path(self.library).resolve(strict=True))
            symbols = ["q21_plan", "q21_launch_pre_v2", "q21_launch_fa_v2", "q21_launch_post_v2"]
            if parallel.sequence_parallel_size > 1:
                symbols.append("q21_launch_sp_v2")
            for symbol in symbols:
                getattr(library, symbol)
        except (OSError, AttributeError) as exc:
            error = exc

        if not self._all_ranks(parallel, error is None, torch.device("cpu")):
            raise RuntimeError(
                f"Qwen-Image-2.1 MonoKernel requested but {self.library} is missing or incompatible on a worker. "
                "Source CANN, set CATLASS_ROOT and run 'python tools/build_monokernel.py qwen_image_21:bf16' "
                "from the editable checkout, then restart all workers. "
                "To use regular decode, omit --monokernel and monokernel_plan."
            ) from error

    @staticmethod
    def _all_ranks(parallel, available, device):
        if parallel.sequence_parallel_size == 1:
            return available
        import torch.distributed as dist

        from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

        sp = get_sp_group()
        flag = torch.tensor([int(available)], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=sp.cpu_group if device.type == "cpu" else sp.device_group)
        return bool(flag.item())

    def _supports_device(self, parallel, device):
        if self._supported is None:
            self._supported = self._all_ranks(parallel, core_count(device) is not None, device)
        return self._supported

    def invalidate(self) -> None:
        self.weights = None

    def plan(self, parallel, x, metadata, prefix_len, *, has_lora=False):
        mode = self._select(parallel, x, metadata, prefix_len, has_lora=has_lora)
        return None if mode is None else partial(self._run, mode)

    def _select(self, parallel, x, metadata, prefix_len, *, has_lora=False):
        if has_lora:
            self.weights = None
            return None
        if (
            x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.shape[0] != 1
            or x.shape[2] != 4096
            or x.shape[1] == 0
            or x.shape[1] + prefix_len > 131072
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not self._supports_device(parallel, x.device)
        ):
            return None
        if parallel.sequence_parallel_size == 1:
            return "single" if metadata is None else None
        if self.mode in ("split", "bridge"):
            return self.mode
        peers = parallel.ulysses_degree
        if (
            metadata is not None
            or parallel.ring_degree > 1
            or parallel.ulysses_mode != "strict"
            or getattr(parallel, "ulysses_a2a_backend", "auto") == "copy_engine"
            or peers < 2
            or HEADS % peers
        ):
            return "bridge"
        if self.mode == "packed" or (self.mode == "auto" and peers in (2, 4) and x.shape[1] < 512):
            return "packed"
        if HEADS % (2 * peers) or (self.mode == "auto" and peers not in (2, 4)):
            return "bridge"
        return "overlap"

    def _run(self, mode, blocks, x, freqs, modulation, cache, branch, metadata, geometry, parallel):
        prefixes = [(entry[branch]["key"], entry[branch]["value"]) for entry in cache]
        p = prefixes[0][0].shape[1]
        if freqs.ndim == 3 and freqs.shape[0] == 1:
            freqs = freqs[0]
        if self.weights is None:
            self.weights = [BlockWeights.from_block(block).pack() for block in blocks]
        key = (mode, p, x.shape[1], torch.npu.current_stream(x.device))
        cached = geometry.get("catlass_split") if geometry is not None else None
        if cached is not None and cached[0] == key:
            plan = cached[1]
        else:
            if mode == "single":
                plan = DecodePlan(self.library, freqs, p)
            else:
                from ..usp import SequencePlan

                plan = SequencePlan(self.library, freqs, p, mode=mode, peers=parallel.ulysses_degree)
            if geometry is not None:
                geometry["catlass_split"] = (key, plan)
        if mode == "single":
            for w, (k, v) in zip(self.weights, prefixes, strict=True):
                x = plan(x, w, modulation, k, v)
            return x
        return plan(x, blocks, self.weights, modulation, prefixes, metadata)
