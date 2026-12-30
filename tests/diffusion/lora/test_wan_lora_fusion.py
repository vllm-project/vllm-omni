# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.testing import assert_close

from vllm_omni.diffusion.lora.loader import WanLoraLoaderMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def make_transformer(dtype: torch.dtype = torch.float32) -> nn.Module:
    module = nn.Module()
    module.proj_out = nn.Linear(1, 1, bias=True, dtype=dtype)
    with torch.no_grad():
        module.proj_out.weight.zero_()
        module.proj_out.bias.zero_()
    return module


def make_adapter(alpha: float | None, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    adapter = {
        "transformer.proj_out.lora_A.weight": torch.ones(2, 1, dtype=dtype),
        "transformer.proj_out.lora_B.weight": torch.ones(1, 2, dtype=dtype),
    }
    if alpha is not None:
        adapter["transformer.proj_out.alpha"] = torch.tensor(alpha)
    return adapter


@pytest.mark.parametrize(
    ("alpha", "bias_key", "expected_weight", "expected_bias"),
    [(0.0, "lora_B.bias", 0, 0), (1.0, "lora_B.bias", 1, 2), (1.0, "bias", 1, 4), (None, "lora_B.bias", 2, 4)],
)
def test_wan_scales_only_the_adapter_projection(
    tmp_path: Path, alpha: float | None, bias_key: str, expected_weight: int, expected_bias: int
) -> None:
    pipeline = WanLoraLoaderMixin()
    pipeline.has_transformer_2 = False
    pipeline.transformer = make_transformer()
    adapter = make_adapter(alpha)
    adapter[f"transformer.proj_out.{bias_key}"] = torch.tensor([4.0])
    path = tmp_path / "adapter.safetensors"
    save_file(adapter, path)
    pipeline.load_lora_weights(str(path), "wan")

    layer = pipeline.transformer.proj_out
    assert layer.weight.item() == expected_weight
    assert layer(torch.zeros(1)).item() == expected_bias
    pipeline.unload_lora_weights("wan")
    assert layer.weight.item() == layer.bias.item() == 0


def test_wan_packed_projection_uses_independent_scales(tmp_path: Path) -> None:
    pipeline = WanLoraLoaderMixin()
    pipeline.has_transformer_2 = False
    module = nn.Module()
    module.qkv = nn.Linear(1, 3, bias=False)
    with torch.no_grad():
        module.qkv.weight.zero_()
    module.stacked_params_mapping = [(".qkv", f".{name}", name) for name in ("q", "k", "v")]
    pipeline.transformer = module
    state = {}
    for name, alpha in (("q", 1.0), ("k", 6.0), ("v", None)):
        state.update({key.replace("proj_out", name): value for key, value in make_adapter(alpha).items()})
    path = tmp_path / "packed.safetensors"
    save_file(state, path)

    pipeline.load_lora_weights(str(path), "wan")
    assert_close(module.qkv.weight, torch.tensor([[1.0], [6.0], [2.0]]))
    pipeline.unload_lora_weights("wan")
    assert_close(module.qkv.weight, torch.zeros_like(module.qkv.weight))


def test_wan_fp16_scale_does_not_overflow_before_matmul(tmp_path: Path) -> None:
    pipeline = WanLoraLoaderMixin()
    pipeline.has_transformer_2 = False
    pipeline.transformer = make_transformer(torch.float16)
    path = tmp_path / "adapter.safetensors"
    save_file(
        {
            "transformer.proj_out.lora_A.weight": torch.tensor([[0.5]], dtype=torch.float16),
            "transformer.proj_out.lora_B.weight": torch.tensor([[40000.0]], dtype=torch.float16),
            "transformer.proj_out.alpha": torch.tensor(2.0),
        },
        path,
    )

    pipeline.load_lora_weights(str(path), "wan")
    assert pipeline.transformer.proj_out.weight.item() == 40000
    pipeline.unload_lora_weights("wan")
    assert pipeline.transformer.proj_out.weight.item() == 0


@pytest.mark.parametrize(
    ("alpha", "a_dtype", "bad_b", "error"),
    [
        pytest.param(6.0, torch.float32, torch.ones(2, 2), "shape", id="shape"),
        pytest.param(6.0, torch.float32, torch.full((1, 2), 12000.0), "non-finite", id="fp16-overflow"),
        pytest.param(None, torch.float32, torch.ones(1, 2, dtype=torch.float16), "dtype", id="mixed-no-alpha"),
        pytest.param(2.0, torch.float32, torch.ones(1, 2, dtype=torch.float16), "dtype", id="mixed-unit-scale"),
        pytest.param(1.0, torch.float32, torch.ones(1, 2, dtype=torch.float16), "dtype", id="mixed-non-unit"),
        pytest.param(None, torch.int8, torch.ones(1, 2, dtype=torch.int8), "dtype", id="int-no-alpha"),
        pytest.param(2.0, torch.int8, torch.ones(1, 2, dtype=torch.int8), "dtype", id="int-unit-scale"),
        pytest.param(1.0, torch.int8, torch.ones(1, 2, dtype=torch.int8), "dtype", id="int-non-unit"),
    ],
)
def test_wan_second_error_leaves_first_adapter_unfused(
    tmp_path: Path, alpha: float | None, a_dtype: torch.dtype, bad_b: torch.Tensor, error: str
) -> None:
    pipeline = WanLoraLoaderMixin()
    pipeline.has_transformer_2 = True
    pipeline.transformer = make_transformer()
    pipeline.transformer_2 = make_transformer(torch.float16)
    high, low = tmp_path / "high.safetensors", tmp_path / "low.safetensors"
    save_file(make_adapter(1.0), high)
    invalid = make_adapter(alpha, dtype=a_dtype)
    invalid["transformer.proj_out.lora_B.weight"] = bad_b
    save_file(invalid, low)

    with pytest.raises(ValueError, match=error):
        pipeline.load_lora_weights([str(high), str(low)], "wan")
    assert not pipeline.lora_loaded
    for module in (pipeline.transformer, pipeline.transformer_2):
        for param in module.parameters():
            assert_close(param, torch.zeros_like(param), rtol=0, atol=0)

    save_file(make_adapter(6.0), low)
    pipeline.load_lora_weights([str(high), str(low)], "wan")
    assert pipeline.transformer.proj_out.weight.item() == 1
    assert pipeline.transformer_2.proj_out.weight.item() == 6
    pipeline.unload_lora_weights("wan")
    assert pipeline.transformer.proj_out.weight.item() == pipeline.transformer_2.proj_out.weight.item() == 0
