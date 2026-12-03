# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Flux3 single-file LoRA loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from vllm.lora.lora_weights import LoRALayerWeights

from vllm_omni.diffusion.models.flux3.flux3_transformer import _build_lora_weights_mapper
from vllm_omni.diffusion.models.flux3.lora import load_flux3_raw_lora
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_HIDDEN = 4
_MLP = 6
_RANK = 2


def _pair(prefix: str, rows: int, cols: int = _HIDDEN) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}.lora_A.weight": torch.randn(_RANK, cols),
        f"{prefix}.lora_B.weight": torch.randn(rows, _RANK),
    }


def _diffusers_block(prefix: str) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for name in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"):
        tensors |= _pair(f"{prefix}.{name}", _HIDDEN)
    tensors |= _pair(f"{prefix}.ff.linear_in", 2 * _MLP)
    tensors |= _pair(f"{prefix}.ff.linear_out", _HIDDEN, cols=_MLP)
    return tensors


def _request(path: Path) -> LoRARequest:
    return LoRARequest("adapter", 7, str(path))


def _mapper():
    return _build_lora_weights_mapper(
        {
            "content_mode_blocks.image.0": False,
            "txt_mode_blocks.0": True,
            "single_blocks.0": True,
        }
    )


def _save(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> Path:
    save_file(tensors, str(path), metadata={"format": "pt", **(metadata or {})})
    return path


def test_diffusers_names_map_to_runtime_modules(tmp_path):
    tensors = (
        _diffusers_block("transformer.mode_blocks.image.0")
        | _diffusers_block("transformer.txt_mode_blocks.0")
        | _diffusers_block("transformer.single_transformer_blocks.0")
    )
    metadata = {"lora_adapter_metadata": json.dumps({"transformer.r": _RANK, "transformer.lora_alpha": 4})}
    path = _save(tmp_path / "creator.safetensors", tensors, metadata)

    loaded = load_flux3_raw_lora(
        lora_request=_request(path), lora_path=path, dtype=torch.float32, weights_mapper=_mapper()
    )

    assert loaded is not None
    model, helper = loaded
    assert model.id == 7
    assert helper.r == _RANK
    assert set(model.loras) == {
        "content_mode_blocks.image.0.qkv.q_proj",
        "content_mode_blocks.image.0.qkv.k_proj",
        "content_mode_blocks.image.0.qkv.v_proj",
        "content_mode_blocks.image.0.attn_out",
        "content_mode_blocks.image.0.mlp_in",
        "content_mode_blocks.image.0.mlp_out",
        "txt_mode_blocks.0.q_proj",
        "txt_mode_blocks.0.k_proj",
        "txt_mode_blocks.0.v_proj",
        "txt_mode_blocks.0.attn_out",
        "txt_mode_blocks.0.mlp_in",
        "txt_mode_blocks.0.mlp_out",
        "single_blocks.0.q_proj",
        "single_blocks.0.k_proj",
        "single_blocks.0.v_proj",
        "single_blocks.0.attn_out",
        "single_blocks.0.mlp_in",
        "single_blocks.0.mlp_out",
    }
    to_q = model.loras["content_mode_blocks.image.0.qkv.q_proj"]
    assert isinstance(to_q, LoRALayerWeights)
    assert to_q.scaling == pytest.approx(4 / _RANK)
    torch.testing.assert_close(to_q.lora_a, tensors["transformer.mode_blocks.image.0.attn.to_q.lora_A.weight"])


def test_mlp_in_keeps_the_fused_gate_up_pair(tmp_path):
    tensors = _diffusers_block("transformer.single_transformer_blocks.0")
    path = _save(tmp_path / "creator.safetensors", tensors)

    model, _ = load_flux3_raw_lora(
        lora_request=_request(path), lora_path=path, dtype=torch.float32, weights_mapper=_mapper()
    )

    mlp_in = model.loras["single_blocks.0.mlp_in"]
    assert isinstance(mlp_in, LoRALayerWeights)
    torch.testing.assert_close(
        mlp_in.lora_b, tensors["transformer.single_transformer_blocks.0.ff.linear_in.lora_B.weight"]
    )


def test_raw_names_with_alpha_keys(tmp_path):
    tensors = _pair("diffusion_model.content_mode_blocks.image.0.q_proj", _HIDDEN)
    tensors["diffusion_model.content_mode_blocks.image.0.q_proj.alpha"] = torch.tensor(1.0)
    path = _save(tmp_path / "raw.safetensors", tensors)

    model, _ = load_flux3_raw_lora(
        lora_request=_request(path), lora_path=path, dtype=torch.bfloat16, weights_mapper=_mapper()
    )

    weights = model.loras["content_mode_blocks.image.0.qkv.q_proj"]
    assert weights.scaling == pytest.approx(1.0 / _RANK)
    assert weights.lora_a.dtype == torch.bfloat16


def test_single_file_directory_is_selected(tmp_path):
    _save(tmp_path / "creator.safetensors", _pair("single_blocks.0.attn_out", _HIDDEN))

    loaded = load_flux3_raw_lora(lora_request=_request(tmp_path), lora_path=tmp_path, dtype=torch.float32)

    assert loaded is not None
    assert set(loaded[0].loras) == {"single_blocks.0.attn_out"}


def test_peft_directory_and_other_models_fall_through(tmp_path):
    peft = tmp_path / "peft"
    peft.mkdir()
    (peft / "adapter_config.json").write_text("{}")
    _save(peft / "adapter_model.safetensors", _pair("single_blocks.0.attn_out", _HIDDEN))
    other = _save(tmp_path / "other.safetensors", _pair("transformer.blocks.0.attn.to_q", _HIDDEN))

    assert load_flux3_raw_lora(lora_request=_request(peft), lora_path=peft, dtype=torch.float32) is None
    assert load_flux3_raw_lora(lora_request=_request(other), lora_path=other, dtype=torch.float32) is None


@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        (
            _pair("single_blocks.0.attn_out", _HIDDEN) | _pair("transformer.blocks.0.attn.to_q", _HIDDEN),
            "not a Flux3 projection",
        ),
        ({"single_blocks.0.attn_out.lora_A.weight": torch.randn(_RANK, _HIDDEN)}, "both A and B"),
        (
            {
                "single_blocks.0.attn_out.lora_A.weight": torch.randn(_RANK, _HIDDEN),
                "single_blocks.0.attn_out.lora_B.weight": torch.randn(_HIDDEN, _RANK + 1),
            },
            "shape mismatch",
        ),
        (
            _pair("single_blocks.0.attn_out", _HIDDEN)
            | _pair("transformer.single_transformer_blocks.0.attn.to_out.0", _HIDDEN),
            "Duplicate",
        ),
    ],
)
def test_invalid_adapters_are_rejected(tmp_path, tensors, message):
    path = _save(tmp_path / "bad.safetensors", tensors)

    with pytest.raises(ValueError, match=message):
        load_flux3_raw_lora(lora_request=_request(path), lora_path=path, dtype=torch.float32)
