# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Run python -m tests.diffusion.models.vidu_s3.benchmark_affine on Ascend 910B."""

import json
from statistics import median
from unittest.mock import patch

import torch
import torch_npu

from vllm_omni.diffusion.models.vidu_s3.kernels import fused
from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm
from vllm_omni.platforms.npu.models import vidu_s3_rms_norm


def measure(fn):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 100


def benchmark(rows, mode, mixed):
    backbone = rows in (72, 129, 216, 387)
    shape = (rows, 4096) if backbone else (1, rows, 4096)
    norm = RMSNorm(4096, affine=False)
    selector = (torch.arange(rows, device="npu") >= rows // 2).long() if mixed else None
    scale_dtype = torch.bfloat16 if backbone else torch.float32

    def reference():
        if backbone:
            y = norm(x) * gate
            if mode:
                y = residual + y
            return (y, norm(y) * scale) if mode == 2 else (y,)
        y = fused.refiner_affine(x, gate, residual if mode else None, selector=selector)
        return (y, fused.refiner_affine(y, scale, selector=selector)) if mode == 2 else (y,)

    def candidate():
        if backbone:
            if mode == 2:
                return fused.backbone_affine_pair(norm, x, gate, residual, scale)
            return (fused.backbone_affine(norm, x, gate, residual if mode else None),)
        if mode == 2:
            return fused.refiner_affine_pair(x, gate, residual, scale, selector=selector, prefer_fused=True)
        return (fused.refiner_affine(x, gate, residual if mode else None, selector=selector, prefer_fused=True),)

    for seed in (42, 123, 2026):
        gen = torch.Generator().manual_seed(seed)
        x, residual = torch.randn(2, *shape, generator=gen).bfloat16().to("npu").unbind()
        scales = torch.randn(2, 4, 4096, generator=gen).to(device="npu", dtype=scale_dtype)
        gate, scale = (scales[:, 1], scales[:, 2]) if mixed else scales[0, 1:3]
        expected = reference()
        with patch.object(vidu_s3_rms_norm, "rms_norm_affine", wraps=vidu_s3_rms_norm.rms_norm_affine) as launch:
            actual = candidate()
            launch.assert_called_once()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    for _ in range(20):
        reference()
        candidate()
    torch.npu.synchronize()
    samples: dict[str, list[float]] = {"reference": [], "candidate": []}
    pairs = [("reference", reference), ("candidate", candidate)]
    for _ in range(7):
        for name, fn in pairs:
            samples[name].append(measure(fn))
        pairs.reverse()
    return dict(
        rows=rows,
        mode=mode,
        mixed=mixed,
        exact=True,
        samples_us=samples,
        median_us={key: median(values) for key, values in samples.items()},
    )


@torch.inference_mode()
def main():
    torch_npu.npu.set_device(0)
    if not torch_npu.npu.get_device_name(0).startswith("Ascend910B"):
        raise RuntimeError("Requires Ascend 910B")
    for rows in (72, 129, 216, 387, 25, 27, 1152, 2064):
        for mixed in [False, True] if rows in (1152, 2064) else [False]:
            for mode in range(3):
                print(json.dumps(benchmark(rows, mode, mixed)), flush=True)


if __name__ == "__main__":
    main()
