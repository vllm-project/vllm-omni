# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-row LoRA output must not depend on how many rows share the GEMM."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.lora.layers.base_linear import DiffusionBaseLinearLayerWithLoRA

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]

# Shapes of a MiniMax-H3 fused QKV projection with a rank-128 adapter. On
# sm_120 cuBLAS rounds these rows differently once a forward drops rows.
IN_DIM = 5376
RANK = 128
OUTPUT_SLICES = (7168, 7168, 7168)
TOTAL_ROWS = 5152
PREFIX_ROWS = (1, 256, 1040, 4096)


@dataclass
class _DummyLoRAConfig:
    fully_sharded_loras: bool = False


class _RowwiseBase:
    """Stands in for a row-invariant base GEMM (FP8 Cutlass in practice), so the
    test isolates the LoRA GEMMs. Each output row copies its input row."""

    def apply(self, _base_layer, x: torch.Tensor, bias: torch.Tensor | None):
        repeats = sum(OUTPUT_SLICES) // x.shape[-1] + 1
        return x.repeat(1, repeats)[:, : sum(OUTPUT_SLICES)].contiguous()


def _qkv_layer(epilogue_scale: float | None) -> DiffusionBaseLinearLayerWithLoRA:
    generator = torch.Generator(device="cuda").manual_seed(0)
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()
    layer.base_layer = type("Base", (), {})()
    layer.base_layer.quant_method = _RowwiseBase()

    lora_a = []
    lora_b = []
    for slice_size in OUTPUT_SLICES:
        a = torch.randn(1, 1, RANK, IN_DIM, generator=generator, device="cuda") * 0.02
        b = torch.randn(1, 1, slice_size, RANK, generator=generator, device="cuda") * 0.02
        lora_a.append(a.bfloat16())
        lora_b.append(b.bfloat16())
    layer.lora_a_stacked = tuple(lora_a)
    layer.lora_b_stacked = tuple(lora_b)
    layer.output_slices = OUTPUT_SLICES
    layer._diffusion_lora_active_slices = (True,) * len(OUTPUT_SLICES)
    layer._diffusion_lora_epilogue_scale = epilogue_scale
    return layer


@pytest.mark.parametrize("epilogue_scale", [None, 0.75])
@torch.inference_mode()
def test_lora_rows_are_bit_identical_across_row_counts(monkeypatch, epilogue_scale):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    layer = _qkv_layer(epilogue_scale)
    generator = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(TOTAL_ROWS, IN_DIM, generator=generator, device="cuda").bfloat16()

    full = layer.apply(x)
    for rows in PREFIX_ROWS:
        prefix = layer.apply(x[:rows].clone())
        assert torch.equal(prefix, full[:rows]), f"rows={rows}"
