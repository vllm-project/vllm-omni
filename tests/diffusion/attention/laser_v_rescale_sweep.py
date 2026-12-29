"""Reproduce the PR #13104 A/B sweep on an Ascend NPU.

Run inside the existing MindIE-SD validation container with
``python laser_sweep_followup.py``. Each output line is one JSON record so the
raw results can be archived or attached to the pull request.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MINDIE_SD_FA_TYPE", "ascend_laser_attention")

import torch
import torch_npu  # noqa: F401
from mindiesd import attention_forward

BASE_SHA = "753d84e"
HEAD_SHA = "01bab39d52b88d9f0eee53fd5e7fdd252420f9fe"
INPUT_SCALE = 256.0
DEVICE_INDEX = 0


def run_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    return attention_forward(
        q,
        k,
        v,
        attn_mask=None,
        opt_mode="manual",
        op_type="fused_attn_score",
        layout="BNSD",
        scale=scale,
    )


def max_abs_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual - expected).abs().max().item())


def case(seq_len: int, head_dim: int, requested_amax: float) -> dict[str, object]:
    batch, heads = 2, 16
    scale = head_dim**-0.5

    def make_input() -> torch.Tensor:
        values = torch.randn(batch, heads, seq_len, head_dim, device="npu")
        values = values * (requested_amax / values.abs().max().clamp(min=1e-6))
        return values.to(torch.bfloat16)

    q, k, v = make_input(), make_input(), make_input()
    old = run_op(q / INPUT_SCALE, k / INPUT_SCALE, v / INPUT_SCALE, scale * INPUT_SCALE**2).float() * INPUT_SCALE
    new = run_op(q / INPUT_SCALE, k / INPUT_SCALE, v, scale * INPUT_SCALE**2).float()
    torch.npu.synchronize()

    return {
        "record": "case",
        "seq_len": seq_len,
        "head_dim": head_dim,
        "dtype": "bfloat16",
        "batch": batch,
        "heads": heads,
        "requested_amax": requested_amax,
        "actual_q_amax": float(q.abs().max().item()),
        "actual_k_amax": float(k.abs().max().item()),
        "actual_v_amax": float(v.abs().max().item()),
        "old_vs_new_max_abs": max_abs_error(old, new),
        "old_vs_new_max_rel": float(((old - new).abs().max() / old.abs().max().clamp(min=1e-6)).item()),
        "old_nonfinite_count": int((~torch.isfinite(old)).sum().item()),
        "new_nonfinite_count": int((~torch.isfinite(new)).sum().item()),
    }


def benchmark() -> dict[str, object]:
    batch, heads, seq_len, head_dim = 2, 16, 256, 128
    requested_amax = 400.0
    scale = head_dim**-0.5

    def make_input() -> torch.Tensor:
        values = torch.randn(batch, heads, seq_len, head_dim, device="npu")
        values = values * (requested_amax / values.abs().max().clamp(min=1e-6))
        return values.to(torch.bfloat16)

    q, k, v = make_input(), make_input(), make_input()

    def time_ms(fn) -> list[float]:
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        repeat_ms_per_call = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(20):
                fn()
            torch.npu.synchronize()
            repeat_ms_per_call.append((time.perf_counter() - start) * 1000 / 20)
        return repeat_ms_per_call

    old_repeats = time_ms(
        lambda: run_op(q / INPUT_SCALE, k / INPUT_SCALE, v / INPUT_SCALE, scale * INPUT_SCALE**2).mul_(INPUT_SCALE)
    )
    new_repeats = time_ms(lambda: run_op(q / INPUT_SCALE, k / INPUT_SCALE, v, scale * INPUT_SCALE**2))
    old_mean = statistics.fmean(old_repeats)
    new_mean = statistics.fmean(new_repeats)
    return {
        "record": "microbenchmark",
        "seq_len": seq_len,
        "head_dim": head_dim,
        "batch": batch,
        "heads": heads,
        "dtype": "bfloat16",
        "requested_amax": requested_amax,
        "warmup_per_path": 5,
        "repeats": 5,
        "calls_per_repeat": 20,
        "old_repeat_ms_per_call": old_repeats,
        "new_repeat_ms_per_call": new_repeats,
        "old_mean_ms_per_call": old_mean,
        "new_mean_ms_per_call": new_mean,
        "old_median_ms_per_call": statistics.median(old_repeats),
        "new_median_ms_per_call": statistics.median(new_repeats),
        "old_range_ms_per_call": [min(old_repeats), max(old_repeats)],
        "new_range_ms_per_call": [min(new_repeats), max(new_repeats)],
        "speedup_by_mean": old_mean / new_mean,
    }


def main() -> None:
    torch.manual_seed(0)
    torch.npu.set_device(DEVICE_INDEX)
    cann_path = Path("/usr/local/Ascend/ascend-toolkit/latest").resolve()
    print(
        json.dumps(
            {
                "record": "environment",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "base_sha": BASE_SHA,
                "head_sha": HEAD_SHA,
                "hardware": "Ascend 910 A3",
                "device_index": DEVICE_INDEX,
                "dtype": "bfloat16",
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_npu": version("torch_npu"),
                "mindiesd": version("mindiesd"),
                "cann": cann_path.name,
                "mindie_sd_fa_type": os.environ["MINDIE_SD_FA_TYPE"],
            },
            sort_keys=True,
        ),
        flush=True,
    )

    for seq_len in (127, 128, 129, 1024, 4096):
        for head_dim, requested_amax in ((128, 400), (128, 2000), (80, 400)):
            print(json.dumps(case(seq_len, head_dim, requested_amax), sort_keys=True), flush=True)
    print(json.dumps(benchmark(), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
