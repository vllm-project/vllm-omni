# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify actual calls in a serial eight-rank benchmark, outside the normal serving path."""

import importlib
import json
import os
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist


def install(pipeline, *, legacy):
    module = "base_flashinfer" if legacy else "flashinfer_moe"
    bank = importlib.import_module("vllm_omni.diffusion.models.magi2.layers.cuda." + module).FlashInferExperts
    original = bank.forward
    decode = pipeline._decode_outputs
    records = []
    calls = []
    mode = os.environ["MAGI2_BENCH_MODE"]
    root = Path(os.environ["MAGI2_BENCH_OUT"])
    if mode != "bf16":
        from flashinfer.fused_moe.multi_head_latent_moe import _blackwell_fused

        backend = _blackwell_fused.nvfp4_backend
        fused = backend.run_full

        @wraps(fused)
        def run_full(x, *args, **kwargs):
            out = fused(x, *args, **kwargs)
            calls.append(len(x))
            return out

        backend.run_full = run_full

    @wraps(original)
    def forward(self, x, **kwargs):
        if not records:
            torch.accelerator.reset_peak_memory_stats(x.device)
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record()
        result = original(self, x, **kwargs)
        after.record()
        count = kwargs.get("video_rows") if self.protected is not None else len(x)
        records.append((id(self), before, after, self.packed.quantization, len(x), count))
        return result

    @wraps(decode)
    def decoded(self, *args, **kwargs):
        try:
            out = decode(self, *args, **kwargs)
            if not (root / "active").exists():
                return out
            name = (root / "active").read_text().strip()
            rank = dist.get_rank()
            torch.accelerator.synchronize()
            if len(records) != 36 * 16 or len({r[0] for r in records}) != 36 or dist.get_world_size() != 8:
                raise RuntimeError(f"Expected 36 routed layers on each of 16 steps, observed {len(records)} calls")
            shapes = set(r[3:] for r in records)
            if len(shapes) != 1:
                raise RuntimeError(f"Inconsistent precision or shapes: {shapes}")
            fmt, total, video = shapes.pop()
            if fmt != ("bf16" if mode == "bf16" else "nvfp4"):
                raise RuntimeError(f"Wrong precision {fmt} for {mode}")
            if (mode == "mixed") != (0 < video < total):
                raise RuntimeError("Unexpected protected token coverage")
            if calls != ([] if mode == "bf16" else [video] * len(records)):
                raise RuntimeError(f"Expected fused backend for {video} tokens, saw {calls[:3]}")
            sample = dict(
                name=name,
                mode=mode,
                rank=rank,
                gpu=torch.cuda.get_device_name(),
                precision=fmt,
                routed_calls=len(records),
                fused_calls=len(calls),
                rows=total,
                protected_rows=total - video,
                peak_gib=torch.accelerator.max_memory_allocated() / 2**30,
                experts_ms=sum(a.elapsed_time(b) for _, a, b, *_ in records),
            )
            (root / f"{name}.rank{rank}.json").write_text(json.dumps(sample))
            return out
        finally:
            records.clear()
            calls.clear()

    bank.forward = forward
    pipeline._decode_outputs = decoded
