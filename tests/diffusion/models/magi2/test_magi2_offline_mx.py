# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ModelSlim loading and the CPU side of the pinned DLO handoff."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.models.magi2.test_magi2_npu_mx import _config
from tests.diffusion.models.magi2.test_magi2_npu_mx import mx_modules as mx_modules
from tests.diffusion.models.magi2.test_magi2_w8a8 import _sharded_config
from vllm_omni.diffusion.models.magi2 import modeling, weight_loading
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline
from vllm_omni.diffusion.offloader import distributed_layerwise_backend as dlo

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_MOE = "block.layers.1.mlp.moe_mlp"
_ATTN = "block.layers.0.attention"


def _model(monkeypatch, bits):
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 2, 1))
    config = _sharded_config(offline=False)
    mode = "mxfp8" if bits == 8 else "mxfp4_mxfp8"
    transformer = modeling.Magi2Transformer(replace(config, moe=replace(config.moe, npu_precision_mode=mode)))
    for block in transformer.layers:
        if isinstance(block.mlp, modeling.Magi2MoELayer):
            block.mlp.use_mhmoe = True
    return transformer


def _export(model, bits):
    generator = torch.Generator().manual_seed(33)
    tensors: dict[str, torch.Tensor] = {}

    def projection(name, rows, width, precision=8):
        dtype = torch.uint8 if precision == 4 else torch.float8_e4m3fn
        for attr, size in (("weight", width * precision // 8), ("weight_scale", width // 32)):
            raw = torch.randint(256, (rows, size), dtype=torch.uint8, generator=generator)
            tensors[f"{name}.{attr}"] = raw.view(dtype) if attr == "weight" else raw

    for name, tensor in model.state_dict().items():
        if name.endswith("moe_mlp.W_gate_up"):
            for expert in (2, 3):
                for part in ("gate", "up", "down"):
                    projection(f"{name.removesuffix('.W_gate_up')}.{expert}.{part}_proj", 128, 128, bits)
        elif name.endswith("moe_mlp.W_down"):
            continue
        elif name.endswith("attention.linear_qkv.weight"):
            m = tensor.shape[0] // 256
            for part, rows in (("q", 128), ("k", 64), ("v", 64)):
                projection(name.replace("linear_qkv.weight", part + "_proj"), m * rows, 128)
        elif name.endswith("attention.linear_proj.weight"):
            projection(name.removesuffix(".weight"), *tensor.shape)
        elif name.endswith(("shared_gate_up_proj.weight", "modality_gate_up_proj.weight")):
            for part in ("gate", "up"):
                projection(name.replace("gate_up_proj.weight", part + "_proj"), tensor.shape[0] // 2, 128)
        elif name.endswith(("shared_down_proj.weight", "modality_down_proj.weight")):
            projection(name.removesuffix(".weight"), *tensor.shape)
        elif name.endswith(".gate_up_proj.weight"):
            for part in ("gate", "up"):
                tensors[name.replace("gate_up", part)] = tensor.new_ones((tensor.shape[0] // 2, tensor.shape[1]))
        else:
            tensors[name] = torch.zeros_like(tensor)
    return tensors


def _write_checkpoint(root, bits, tensors):
    shards: dict[str, dict[str, torch.Tensor]] = {"a.safetensors": {}, "b.safetensors": {}}
    desc: dict[str, str | int] = {"group_size": 32, "model_quant_type": f"W{bits}A{bits}_MXFP{bits}"}
    index: dict[str, str] = {}
    for name, value in tensors.items():
        filename = "a.safetensors" if name.endswith("_scale") else "b.safetensors"
        shards[filename][name] = value
        index[name] = filename
        desc[name] = "FLOAT"
        if value.dtype in (torch.float8_e4m3fn, torch.uint8):
            desc[name] = desc["model_quant_type"] if ".moe_mlp." in name else "W8A8_MXFP8"
    for filename, shard in shards.items():
        save_file(shard, root / filename)
    index[f"{_MOE}.0.gate_proj.weight"] = "other-rank.safetensors"
    (root / weight_loading.MX_INDEX).write_text(json.dumps({"weight_map": index}))
    (root / weight_loading.MX_DESCRIPTION).write_text(json.dumps(desc))


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.usefixtures("mx_modules")
def test_modelslim_prepack_and_rebind(tmp_path, monkeypatch, bits):
    from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe_quant, serialized_mx

    model = _model(monkeypatch, bits)
    expected = set(model.state_dict())
    base = tmp_path / "base"
    base.mkdir()
    data = _export(model, bits)
    _write_checkpoint(base, bits, data)
    pipeline = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
    nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline.checkpoint_root = str(tmp_path)
    pipeline._offline_mx_bits = bits
    pipeline._parallel_group = SimpleNamespace(rank=1)
    reader = iter([("unexpected", torch.empty(0))])
    monkeypatch.setattr(mh_moe_quant, "_quantize_mx", lambda *a, **kw: pytest.fail("requantized"))
    with torch.inference_mode():
        loaded = pipeline.load_weights(reader)
    assert next(reader)[0] == "unexpected"
    assert loaded == {"transformer." + key for key in expected}
    with pytest.raises(RuntimeError, match="Restart"):
        pipeline.load_weights(iter(()))

    layer = model.layers[1].mlp
    banks = {name + suffix for name in ("gate", "up", "down", "fc1", "fc2") for suffix in ("", "_scale")}
    assert banks <= dict(layer.named_buffers(recurse=False)).keys()
    assert banks.isdisjoint(layer.state_dict())
    assert not hasattr(layer.moe_mlp, "W_gate_up") and not hasattr(layer.moe_mlp, "W_down")
    for kind in ("shared", "modality"):
        assert not hasattr(layer, f"{kind}_gate_up_proj") and not hasattr(layer, f"{kind}_down_proj")
    for part in ("gate", "up", "down"):
        for i, expert in enumerate((2, 3)):
            key = f"{_MOE}.{expert}.{part}_proj"
            assert torch.equal(getattr(layer, part)[i], data[key + ".weight"].view(torch.uint8))
            assert torch.equal(getattr(layer, part + "_scale")[i], data[key + ".weight_scale"])
    fc1 = layer.fc1.view(4, 2, 128, 128)
    assert torch.equal(fc1[0, 0], data["block.layers.1.mlp.shared_gate_proj.weight"].view(torch.uint8))
    assert torch.equal(fc1[1:, 1].flatten(0, 1), data["block.layers.1.mlp.modality_up_proj.weight"].view(torch.uint8))

    attention = model.layers[0].attention
    for proj in (attention.linear_qkv, attention.linear_proj):
        assert isinstance(proj.quant_method, serialized_mx.GroupedMXFP8Method)
        assert set(dict(proj.named_buffers())) == {"weight", "weight_scale"}
        assert not proj.state_dict()
    qkv = attention.linear_qkv
    for suffix in ("weight", "weight_scale"):
        parts = [
            data[f"{_ATTN}.{part}_proj.{suffix}"].view(torch.uint8).view(3, rows, -1)
            for part, rows in (("q", 128), ("k", 64), ("v", 64))
        ]
        packed = getattr(qkv, suffix)
        assert packed.is_contiguous() and not packed.is_inference()
        assert torch.equal(packed.view(torch.uint8).transpose(1, 2).flatten(2), torch.cat(parts, 1))

    def allocate(count, dtype, *, pin_memory):
        assert pin_memory
        return torch.zeros(count, dtype=dtype)

    monkeypatch.setattr(dlo, "zeros_for_storage", allocate)
    monkeypatch.setattr(dlo, "current_omni_platform", torch.cpu)
    _check_dlo_prefetch(model, torch.device("cpu"))


@torch.no_grad()
def _check_dlo_prefetch(model, device):
    from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe_quant

    block = model.layers[1]

    def operands():
        experts = mh_moe_quant.get_mx_operands(block.mlp)
        qkv, proj = block.attention.linear_qkv, block.attention.linear_proj
        tensors = [t for group in experts.values() for t in group]
        return (*tensors, qkv.weight, qkv.weight_scale, proj.weight, proj.weight_scale)

    assert all(not t.is_inference() for t in operands())
    expected = [t.view(torch.uint8).clone() for t in operands()]
    hook = dlo.DistributedLayerwiseOffloadHook(block, device, dp_group=None, dp_size=1, rank=0, pin_memory=True)
    hook.initialize_hook(model.layers[0])
    assert all(t.numel() == 0 for t in operands())
    if device.type == "npu":
        assert all(shard.is_pinned() for shard in hook.cpu_shards.values())

    addresses = []
    for slot in (0, 1, 0):
        hook.prefetch_layer(slot)
        hook._wait_for_weights(slot)
        addresses.append(tuple(t.data_ptr() for t in operands()))
        for tensor, reference in zip(operands(), expected, strict=True):
            assert tensor.device == device
            assert torch.equal(tensor.cpu().view(torch.uint8), reference)
    assert addresses[0] == addresses[2]
    assert all(a != b for a, b in zip(addresses[0], addresses[1], strict=True))


@pytest.mark.parametrize("bad", ["shape", "dtype", "scale", "scheme", "shard"])
@pytest.mark.usefixtures("mx_modules")
def test_invalid_export(tmp_path, monkeypatch, bad):
    from vllm_omni.diffusion.models.magi2.layers.npu import serialized_mx

    model = _model(monkeypatch, 4)
    tensors = _export(model, 4)
    key = f"{_MOE}.3.gate_proj.weight_scale"
    if bad == "shape":
        tensors[key] = tensors[key].T.contiguous()
    if bad == "dtype":
        tensors[key] = tensors[key].view(torch.int8)
    _write_checkpoint(tmp_path, 4, tensors)
    if bad == "scheme":
        path = tmp_path / weight_loading.MX_DESCRIPTION
        meta = json.loads(path.read_text())
        meta[key] = "W8A8_MXFP8"
        path.write_text(json.dumps(meta))
    if bad in ("scale", "shard"):
        path = tmp_path / weight_loading.MX_INDEX
        index = json.loads(path.read_text())
        if bad == "scale":
            del index["weight_map"][key]
        else:
            index["weight_map"][key] = "../unexpected.safetensors"
        path.write_text(json.dumps(index))
    with pytest.raises(ValueError) as exc:
        serialized_mx.load_mxfp_weights(model, tmp_path, 4)
    assert key in str(exc.value)


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ({"pin_cpu_memory": False}, "pinned rank-local"),
        ({"dlo_use_allgather": True}, "dlo-no-use-allgather"),
        ({"enable_broadcast_weight_load": True}, "broadcast"),
        ({"enable_distributed_layerwise_offload": False}, "pinned rank-local"),
    ],
)
def test_offline_dlo_placement(tmp_path, monkeypatch, override, error):
    base = tmp_path / "base"
    base.mkdir()
    (base / weight_loading.MX_DESCRIPTION).touch()
    config = _config(monkeypatch, "npu", None, model=str(tmp_path))
    weight_loading.validate_base_weights(config)
    with pytest.raises(ValueError, match=error):
        weight_loading.validate_base_weights(_config(monkeypatch, "npu", None, model=str(tmp_path), **override))


@pytest.mark.parametrize("prefix", ["text_encoder", "text_encoder.model.layers.0"])
def test_online_dit_rejects_serialized_text_opt_out(tmp_path, monkeypatch, prefix):
    text = tmp_path / "text_encoder"
    text.mkdir()
    (text / weight_loading.MX_DESCRIPTION).touch()
    spec = {"transformer": {"method": "mxfp8"}}
    weight_loading.validate_base_weights(_config(monkeypatch, "npu", spec, model=str(tmp_path)))
    config = _config(monkeypatch, "npu", {**spec, prefix: None}, model=str(tmp_path))
    with pytest.raises(ValueError, match="text_encoder"):
        weight_loading.validate_base_weights(config)


@pytest.mark.parametrize("local_mx", [True, False])
@pytest.mark.usefixtures("mx_modules")
def test_mixed_checkpoint_ranks_cannot_fall_back_independently(monkeypatch, local_mx):
    from vllm_omni.diffusion.models.magi2 import attention_parallel
    from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe

    model = _model(monkeypatch, 8)
    for block in model.layers:
        if isinstance(block.mlp, modeling.Magi2MoELayer):
            block.mlp.use_mhmoe = False
            block.mlp.moe_mlp.npu_precision_mode = "mxfp8" if local_mx else None
    peer_votes = iter([False] * len(mh_moe._D512_OPS) + [local_mx])

    def agree(group, enabled):
        peer_enabled = next(peer_votes)
        return enabled and peer_enabled

    monkeypatch.setattr(attention_parallel, "agree_enabled", agree)
    with pytest.raises(RuntimeError, match="all HP ranks"):
        mh_moe.enable_mhmoe_if_available(model)
    assert not model.layers[1].mlp.use_mhmoe
    assert next(peer_votes, None) is None


def test_mxfp8_projection_uses_shared_layout_and_skips_empty_rows(monkeypatch):
    from vllm_omni.diffusion.models.magi2.weight_loading import mxfp8_linear
    from vllm_omni.quantization import npu_mx

    x = torch.ones(2, 96, dtype=torch.bfloat16)
    weight = torch.arange(96).repeat(16, 1).to(torch.float8_e4m3fn)
    scale = torch.arange(48, dtype=torch.uint8).reshape(16, 3)

    def apply(inputs, packed, scales, bits, bias):
        assert inputs is x and bias is None and bits == 8
        assert packed.shape == (16, 128) and scales.shape == (16, 2, 2)
        torch.testing.assert_close(packed[:, :96], weight.view(torch.uint8))
        assert not packed[:, 96:].count_nonzero()
        unpacked = scales.flatten(1)
        torch.testing.assert_close(unpacked[:, :3], scale)
        assert not unpacked[:, 3].count_nonzero()
        return inputs[:, :16]

    monkeypatch.setattr(npu_mx, "native_mx_linear", apply)
    assert mxfp8_linear(x, weight, scale).shape == (2, 16)
    assert mxfp8_linear(x[:0], weight, scale).shape == (0, 16)
