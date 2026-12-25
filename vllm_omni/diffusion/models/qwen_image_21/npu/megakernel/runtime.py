# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned packed weights, request-owned RoPE and scratch."""

from pathlib import Path

import torch

from vllm_omni.platforms.npu.megakernel.runtime import core_count, supports_launch

from .bf16.plan import HEADS, BlockWeights, DecodePlan


class DecodeStack:
    def __init__(self, library=None, mode="auto", *, precision="bf16"):
        if precision != "bf16":
            raise NotImplementedError(f"Qwen-Image-2.1 fused decode supports BF16 only, got {precision!r}")
        if mode not in ("auto", "split", "bridge", "packed", "overlap"):
            raise ValueError(f"unknown Qwen-Image-2.1 CATLASS mode {mode}")
        self.library = library if library is not None else Path(__file__).parent / "bf16" / "libqwen21_block.so"
        self.mode = mode
        self.weights = None
        self._supported = None

    def _supports_device(self, parallel, device):
        # Agree once per worker before selecting different collective schedules.
        if self._supported is None:
            name = "q21_launch_sp" if parallel.sequence_parallel_size > 1 else "q21_launch_zn"
            supported = supports_launch(self.library, name, core_count(device))
            if parallel.sequence_parallel_size > 1:
                import torch.distributed as dist

                from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

                flag = torch.tensor([int(supported)], dtype=torch.int32, device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_sp_group().device_group)
                supported = bool(flag.item())
            self._supported = supported
        return self._supported

    def select(self, parallel, x, metadata, prefix_len):
        if (
            x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.shape[0] != 1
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

    def __call__(self, mode, blocks, x, freqs, modulation, cache, branch, metadata, geometry, parallel):
        prefixes = [(entry[branch]["key"], entry[branch]["value"]) for entry in cache]
        p = prefixes[0][0].shape[1]
        # The per-request text mask can introduce a singleton batch dimension.
        if freqs.ndim == 3 and freqs.shape[0] == 1:
            freqs = freqs[0]
        if self.weights is None:
            self.weights = [BlockWeights.from_block(block).pack() for block in blocks]
        # The request geometry is already keyed on image layout and branch.
        # Equal token counts alone cannot distinguish transposed aspect ratios.
        key = (mode, p, x.shape[1], torch.npu.current_stream(x.device))
        cached = geometry.get("catlass") if geometry is not None else None
        if cached is not None and cached[0] == key:
            plan = cached[1]
        else:
            if mode == "single":
                plan = DecodePlan(self.library, freqs, p)
            else:
                from .usp import SequencePlan

                plan = SequencePlan(self.library, freqs, p, mode=mode, peers=parallel.ulysses_degree)
            if geometry is not None:
                geometry["catlass"] = (key, plan)
        if mode == "single":
            for w, (k, v) in zip(self.weights, prefixes, strict=True):
                x = plan(x, w, modulation, k, v)
            return x
        return plan(x, blocks, self.weights, modulation, prefixes, metadata)
