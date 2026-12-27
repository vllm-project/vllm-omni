# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.lora.lora_model import LoRAModel
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear

from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import QwenImage21Pipeline
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    QwenImage21SwiGLUFeedForward,
    QwenImage21Transformer2DModel,
)
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MLP = "transformer_blocks.0.img_mlp"
_A = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
_GATE_B = torch.arange(1, 13, dtype=torch.float32).reshape(6, 2)
_UP_B = -7 - _GATE_B
_OUT_A = torch.arange(1, 13, dtype=torch.float32).reshape(2, 6)
_OUT_B = torch.arange(1, 9, dtype=torch.float32).reshape(4, 2)


@pytest.fixture
def build_pipeline(monkeypatch):
    def cpu_gemm(_layer, inputs, weight, bias=None):
        return torch.nn.functional.linear(inputs, weight, bias)

    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda *_args, **_kwargs: cpu_gemm)

    def build(tp_size=1, tp_rank=0):
        for mod in (linear, parameter):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: tp_size)
            monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: tp_rank)
        pipe = QwenImage21Pipeline.__new__(QwenImage21Pipeline)
        torch.nn.Module.__init__(pipe)
        pipe.transformer = QwenImage21Transformer2DModel.__new__(QwenImage21Transformer2DModel)
        torch.nn.Module.__init__(pipe.transformer)
        pipe.transformer._nz_weights_supported = False
        pipe.transformer.load_weights([])  # Publish the model's real packed QKV mapping.
        block = torch.nn.Module()
        block.img_mlp = QwenImage21SwiGLUFeedForward(4, 6)
        # Compare each rank's row-parallel partial result before all-reduce.
        block.img_mlp.out.reduce_results = False
        for param in block.parameters():
            param.fill_(0.25)
        pipe.transformer.transformer_blocks = torch.nn.ModuleList([block])
        return pipe

    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        yield build


def _write_adapter(directory, *, packed=True, bare=False, invalid=None):
    directory.mkdir()
    if packed:
        factors = {"gate_up": (_A, torch.cat((_GATE_B, _UP_B)))}
    else:
        factors = {"gate_layer": (_A, _GATE_B), "proj": (_A, _UP_B)}
    factors["out"] = (_OUT_A, _OUT_B)
    if invalid == "conflict":
        factors["gate_layer"] = (_A, _GATE_B)
    if invalid == "unknown":
        factors["missing_layer"] = (_A, _GATE_B)
    if invalid == "unbound":
        # Valid suffix on a non-existent block must not be discarded.
        factors["phantom.proj"] = (_A, _UP_B)
    if invalid == "input-width":
        factors["gate_up"] = (_A[:, :-1].contiguous(), factors["gate_up"][1])
    if invalid == "output-width":
        factors["gate_up"] = (_A, factors["gate_up"][1][:-1])
    if invalid == "rank":
        factors["gate_up"] = (_A, factors["gate_up"][1][:, :1].contiguous())
    weights = {}
    prefix = ("diffusion_model." if packed else "transformer.") if bare else "base_model.model.transformer."
    for layer, (a, b) in factors.items():
        stem = f"{prefix}{_MLP}.{layer}"
        if layer != "gate_up" or invalid != "missing-A":
            weights[f"{stem}.lora_A.weight"] = a.clone()
        if layer != "gate_up" or invalid != "missing-B":
            weights[f"{stem}.lora_B.weight"] = b.clone()
    if invalid == "duplicate-source":
        for name, tensor in list(weights.items()):
            weights[name.removeprefix("base_model.model.")] = tensor.clone()
    if bare:
        config = directory / "config.yaml"
        if invalid == "malformed-config":
            config.write_text("config: [")
        elif invalid == "unreadable-config":
            config.mkdir()
        elif invalid != "missing-config":
            config.write_text(
                "config:\n  process:\n    - model:\n        arch: qwen_image_2\n"
                "      network:\n        type: lora\n        linear: 2\n        linear_alpha: 3\n"
            )
        path = directory / "model.safetensors"
    else:
        targets = ["gate_up"] if invalid == "excluded-out" else list(factors)
        (directory / "adapter_config.json").write_text(json.dumps(dict(r=2, lora_alpha=3, target_modules=targets)))
        path = directory / "adapter_model.safetensors"
    save_file(weights, path)
    return path if bare else directory


def _request(path, adapter_id):
    return LoRARequest(lora_name=path.stem, lora_int_id=adapter_id, lora_path=str(path))


@pytest.mark.parametrize(("tp_size", "tp_rank"), [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("layout", ["peft-dir", "author-file", "author-dir"])
def test_qwen21_packed_and_split_runtime(tmp_path, build_pipeline, tp_size, tp_rank, layout):
    bare = layout != "peft-dir"
    packed = _write_adapter(tmp_path / "packed", bare=bare)
    split = _write_adapter(tmp_path / "split", packed=False, bare=bare)
    if layout == "author-dir":
        packed, split = packed.parent, split.parent
    pipe = build_pipeline(tp_size, tp_rank)
    mlp = pipe.transformer.transformer_blocks[0].img_mlp
    x = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    rows = slice(tp_rank * (6 // tp_size), (tp_rank + 1) * (6 // tp_size))
    local_x = torch.arange(1, 13, dtype=torch.float32).reshape(2, 6)[:, rows]
    inputs = {"gate_layer": x, "proj": x, "out": local_x}
    base = {name: getattr(mlp, name)(values) for name, values in inputs.items()}
    delta = {
        "gate_layer": (x @ _A.T) @ _GATE_B[rows].T,
        "proj": (x @ _A.T) @ _UP_B[rows].T,
        "out": (local_x @ _OUT_A[:, rows].T) @ _OUT_B.T,
    }
    manager = DiffusionLoRAManager(
        pipe, torch.device("cpu"), torch.float32, max_cached_adapters=2, lora_path=str(packed), lora_scale=0.5
    )

    def check(scale):
        for name, values in inputs.items():
            actual = getattr(mlp, name)(values)
            torch.testing.assert_close(actual, base[name] + delta[name] * (3 / 2) * scale, rtol=0, atol=0)

    check(0.5)
    manager.set_request_adapter(None)
    check(0)
    loaded_at_startup = manager.list_adapters()[0]
    manager.set_request_adapter(_request(packed, loaded_at_startup), 0.5)
    check(0.5)
    manager.set_request_adapter(_request(split, 2), 0.25)
    check(0.25)
    manager.set_request_adapter(_request(packed, loaded_at_startup), 0.75)
    check(0.75)


def test_qwen21_author_directory_requires_explicit_file_for_multiple_weights(tmp_path, build_pipeline):
    packed = _write_adapter(tmp_path / "author", bare=True)
    split = _write_adapter(tmp_path / "split", packed=False, bare=True)
    split = split.rename(packed.parent / "split.safetensors")
    pipe = build_pipeline()
    manager = DiffusionLoRAManager(pipe, torch.device("cpu"), torch.float32, max_cached_adapters=2)
    with pytest.raises(ValueError, match=r"Multiple .*safetensors.*explicit"):
        manager.set_request_adapter(_request(packed.parent, 1))

    mlp = pipe.transformer.transformer_blocks[0].img_mlp
    x = torch.ones(1, 4)
    base = mlp.gate_layer(x)
    for adapter_id, path in enumerate((packed, split), start=2):
        manager.set_request_adapter(_request(path, adapter_id))
        torch.testing.assert_close(mlp.gate_layer(x) - base, (x @ _A.T) @ _GATE_B.T * 1.5)


@pytest.mark.parametrize("extension", ["safetensors", "bin", "pt"])
def test_qwen21_standard_peft_directory_takes_precedence(tmp_path, build_pipeline, mocker, extension):
    directory = _write_adapter(tmp_path / "standard", packed=False)
    if extension != "safetensors":
        weights = directory / "adapter_model.safetensors"
        torch.save(load_file(weights), directory / f"adapter_model.{extension}")
        weights.unlink()
    (directory / "config.yaml").write_text("unused")
    (directory / "other.safetensors").touch()
    shared = mocker.spy(LoRAModel, "from_local_checkpoint")
    manager = DiffusionLoRAManager(build_pipeline(), torch.device("cpu"), torch.float32)
    manager.set_request_adapter(_request(directory, 1))
    shared.assert_called_once()


@pytest.mark.parametrize(
    ("canonical", "alias"),
    [(".attn.to_out.", ".attn.to_out.0."), ("base_model.model.transformer.", "base_model.model.diffusion_model.")],
)
def test_qwen21_split_directory_aliases_match_shared_loader(tmp_path, build_pipeline, mocker, canonical, alias):
    pipe = build_pipeline()
    block = pipe.transformer.transformer_blocks[0]
    block.attn = torch.nn.Module()
    block.attn.to_out = linear.RowParallelLinear(4, 4, bias=False, return_bias=False, reduce_results=False)
    block.attn.to_out.weight.zero_()
    x = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)

    def outputs():
        return block.img_mlp.gate_layer(x), block.img_mlp.proj(x), block.attn.to_out(x)

    stem = "base_model.model.transformer.transformer_blocks.0"
    weights = {
        f"{stem}.img_mlp.gate_layer.lora_A.weight": _A,
        f"{stem}.img_mlp.gate_layer.lora_B.weight": _GATE_B,
        f"{stem}.img_mlp.proj.lora_A.weight": _A + 1,
        f"{stem}.img_mlp.proj.lora_B.weight": _UP_B,
        f"{stem}.attn.to_out.lora_A.weight": _A + 2,
        f"{stem}.attn.to_out.lora_B.weight": _OUT_B,
    }
    config = dict(r=2, lora_alpha=3, target_modules=["gate_layer", "proj", "to_out"])
    reference, exported = tmp_path / "reference", tmp_path / "exported"
    for directory in (reference, exported):
        directory.mkdir()
        (directory / "adapter_config.json").write_text(json.dumps(config))
    save_file(weights, reference / "adapter_model.safetensors")
    save_file({k.replace(canonical, alias): v for k, v in weights.items()}, exported / "adapter_model.safetensors")

    shared = mocker.spy(LoRAModel, "from_local_checkpoint")
    manager = DiffusionLoRAManager(pipe, torch.device("cpu"), torch.float32, max_cached_adapters=2)
    base = outputs()
    manager.set_request_adapter(_request(reference, 1), 0.5)
    shared.assert_called_once()
    expected = outputs()
    assert all(torch.count_nonzero(y - b) for y, b in zip(expected, base))
    manager.set_request_adapter(None)
    torch.testing.assert_close(outputs(), base, atol=0, rtol=0)
    manager.set_request_adapter(_request(exported, 2), 0.5)
    shared.assert_called_once()
    torch.testing.assert_close(outputs(), expected, atol=0, rtol=0)


def test_qwen21_packed_rank_pattern(tmp_path, build_pipeline):
    stem = f"base_model.model.transformer.{_MLP}"
    out_a, out_b = _OUT_A[:1], _OUT_B[:, :1].contiguous()
    save_file(
        {
            f"{stem}.gate_up.lora_A.weight": _A,
            f"{stem}.gate_up.lora_B.weight": torch.cat((_GATE_B, _UP_B)),
            f"{stem}.out.lora_A.weight": out_a,
            f"{stem}.out.lora_B.weight": out_b,
        },
        tmp_path / "adapter_model.safetensors",
    )
    config = {
        "r": 1,
        "lora_alpha": 3,
        "target_modules": ["gate_up", "out"],
        "rank_pattern": {"gate_up": 2},
        "alpha_pattern": {"gate_up": 5},
    }
    (tmp_path / "adapter_config.json").write_text(json.dumps(config))
    pipe = build_pipeline()
    mlp = pipe.transformer.transformer_blocks[0].img_mlp
    x = torch.arange(1, 5, dtype=torch.float32)
    out_x = torch.arange(1, 7, dtype=torch.float32)
    base_gate, base_up, base_out = mlp.gate_layer(x), mlp.proj(x), mlp.out(out_x)

    manager = DiffusionLoRAManager(pipe, torch.device("cpu"), torch.float32)
    manager.set_request_adapter(_request(tmp_path, 1), 0.5)
    assert manager._registered_adapters[1].rank == 2
    torch.testing.assert_close(mlp.gate_layer(x) - base_gate, (x @ _A.T) @ _GATE_B.T * (5 / 2) * 0.5)
    torch.testing.assert_close(mlp.proj(x) - base_up, (x @ _A.T) @ _UP_B.T * (5 / 2) * 0.5)
    torch.testing.assert_close(mlp.out(out_x) - base_out, (out_x @ out_a.T) @ out_b.T * 3 * 0.5)


@pytest.mark.parametrize("bare", [True, False], ids=["author-layout", "peft-physical-qkv"])
def test_qwen21_adapter_aliases_with_attention(tmp_path, build_pipeline, bare):
    path = _write_adapter(tmp_path / "packed", bare=bare)
    weight_file = path if bare else path / "adapter_model.safetensors"
    weights = load_file(weight_file)
    if not bare:
        config = {
            "r": 2,
            "lora_alpha": 3,
            "target_modules": ["gate_up", "out", "to_qkv", "to_out"],
            "alpha_pattern": {"gate_up": 4, r"attn\.to_out\.0": 5},
        }
        (path / "adapter_config.json").write_text(json.dumps(config))
    pipe = build_pipeline(tp_size=2, tp_rank=1)
    attn = torch.nn.Module()
    pipe.transformer.transformer_blocks[0].attn = attn
    attn.to_qkv = linear.QKVParallelLinear(4, 2, 2, bias=False, return_bias=False)
    attn.to_out = linear.RowParallelLinear(4, 4, bias=False, return_bias=False, reduce_results=False)
    for param in attn.parameters():
        param.zero_()
    for index, name in enumerate(["to_q", "to_k", "to_v", "to_out.0"]):
        stem = f"diffusion_model.transformer_blocks.0.attn.{name}"
        weights[f"{stem}.lora_A.weight"] = _A + index
        weights[f"{stem}.lora_B.weight"] = _OUT_B + index
    save_file(weights, weight_file)

    x = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    mlp = pipe.transformer.transformer_blocks[0].img_mlp
    base_gate = mlp.gate_layer(x)
    base_up = mlp.proj(x)
    manager = DiffusionLoRAManager(pipe, torch.device("cpu"), torch.float32, max_cached_adapters=2)
    qkv = torch.cat([(x @ (_A + i).T) @ (_OUT_B + i)[2:].T for i in range(3)], dim=-1)
    partial_out = (x[:, 2:] @ (_A + 3)[:, 2:].T) @ (_OUT_B + 3).T
    # Load a second name for the same checkpoint after the projections have been wrapped.
    for adapter_id, scale in [(1, 0.5), (2, 0.25), (1, 0.75)]:
        request = LoRARequest(lora_name=f"alias-{adapter_id}", lora_int_id=adapter_id, lora_path=str(path))
        manager.set_request_adapter(request, scale)
        torch.testing.assert_close(attn.to_qkv(x), qkv * 1.5 * scale, atol=0, rtol=0)
        out_scale = (3 if bare else 5) / 2 * scale
        torch.testing.assert_close(attn.to_out(x[:, 2:]), partial_out * out_scale, atol=0, rtol=0)
        mlp_scale = (3 if bare else 4) / 2 * scale
        torch.testing.assert_close(mlp.gate_layer(x) - base_gate, (x @ _A.T) @ _GATE_B[3:].T * mlp_scale)
        torch.testing.assert_close(mlp.proj(x) - base_up, (x @ _A.T) @ _UP_B[3:].T * mlp_scale)


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("missing-A", "both.*lora_A.*lora_B"),
        ("missing-B", "both.*lora_A.*lora_B"),
        ("input-width", "gate_up.*shape"),
        ("output-width", "gate_up.*shape"),
        ("rank", "gate_up.*shape"),
        ("conflict", "[Cc]onflict.*gate_layer"),
        ("unknown", "missing_layer"),
        ("unbound", "phantom"),
        ("missing-config", "rank and alpha.*config.yaml"),
        ("malformed-config", r"Invalid Qwen-Image-2\.1 LoRA training config .*config\.yaml"),
        ("unreadable-config", r"Invalid Qwen-Image-2\.1 LoRA training config .*config\.yaml"),
        ("duplicate-source", "[Cc]onflict"),
        ("excluded-out", "out.*target_modules"),
    ],
)
def test_qwen21_invalid_adapter_recovers_base_and_previous_adapter(tmp_path, build_pipeline, invalid, message):
    valid = _write_adapter(tmp_path / "valid", packed=False)
    bad = _write_adapter(tmp_path / "invalid", invalid=invalid, bare=invalid.endswith("-config"))
    pipe = build_pipeline()
    mlp = pipe.transformer.transformer_blocks[0].img_mlp
    x = torch.ones(1, 4)
    out_x = torch.ones(1, 6)

    def outputs():
        return [mlp.gate_layer(x), mlp.proj(x), mlp.out(out_x)]

    base = outputs()
    manager = DiffusionLoRAManager(pipe, torch.device("cpu"), torch.float32, max_cached_adapters=3)
    manager.set_request_adapter(_request(valid, 1))
    enabled = outputs()
    assert all(torch.count_nonzero(a - b) for a, b in zip(enabled, base))
    with pytest.raises(ValueError, match=message):
        manager.set_request_adapter(_request(bad, 2))
    manager.set_request_adapter(None)
    torch.testing.assert_close(outputs(), base, atol=0, rtol=0)
    manager.set_request_adapter(_request(valid, 1))
    torch.testing.assert_close(outputs(), enabled, atol=0, rtol=0)


def test_qwen21_merged_capability_guard(build_pipeline):
    with pytest.raises(ValueError, match="merged LoRA|SupportsMergedLoRA"):
        DiffusionLoRAManager(build_pipeline(), torch.device("cpu"), torch.float32, lora_application="merged")
