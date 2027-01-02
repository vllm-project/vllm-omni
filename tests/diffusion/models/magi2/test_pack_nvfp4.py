# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage of the MAGI-2 offline packer and the reader's on-disk contract."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from vllm_omni.diffusion.models.magi2 import pack_nvfp4 as pack
from vllm_omni.diffusion.models.magi2.configuration import Magi2Config, Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.layers.cuda import nvfp4_stream

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_PREFIX = "block.layers.2.mlp.moe_mlp."
_SHARD = "model-00002-of-00002.safetensors"
_INDEX = "model.safetensors.index.json"
_STATS = "audio_latent_stats.safetensors"


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(nvfp4_stream, "_flashinfer_build", lambda: "0.7.6.post1@abc123")
    moe = Magi2MoEConfig(
        num_heads=16,
        num_experts=2,
        top_k=1,
        layers=(2,),
        expert_intermediate_size=6,
        split_merge_intermediate_size=64,
    )
    monkeypatch.setattr(pack, "_CONFIG", Magi2Config(moe=moe))
    layout = tuple(((64, 64), dtype, tag) for _, dtype, tag in pack.PAIR_LAYOUT[:4]) + pack.PAIR_LAYOUT[4:]
    monkeypatch.setattr(pack, "PAIR_LAYOUT", layout)
    monkeypatch.setattr(nvfp4_stream, "PAIR_LAYOUT", layout)
    weights = {
        _PREFIX + "W_gate_up": torch.arange(32 * 12 * 4).reshape(32, 12, 4).bfloat16(),
        _PREFIX + "W_down": torch.arange(32 * 4 * 6).reshape(32, 4, 6).bfloat16(),
        _PREFIX + "router.weight": torch.arange(32 * 4).reshape(32, 4).float(),
        _PREFIX + "router.expert_bias": torch.arange(32).float(),
        "block.layers.2.attention.linear_g.weight": torch.ones(4, 4, dtype=torch.bfloat16),
    }
    base = tmp_path / "base"
    base.mkdir()
    other = "model-00001-of-00002.safetensors"
    save_file({"embed.weight": torch.arange(4).float()}, base / other)
    save_file(weights, base / _SHARD)
    save_file({"mean": torch.zeros(1)}, base / _STATS)
    mapping = {key: _SHARD for key in weights}
    mapping["embed.weight"] = other
    (base / _INDEX).write_text(json.dumps({"weight_map": mapping}))
    return weights


def _packed(pair):
    matrices = tuple(
        torch.full(shape, pair * 4 + i, dtype=torch.uint8).view(dtype)
        for i, (shape, dtype, _) in enumerate(pack.PAIR_LAYOUT[:4])
    )
    return (*matrices, torch.tensor([pair + 0.5]))


def test_pack_checkpoint(checkpoint, tmp_path, monkeypatch):
    calls: list[int] = []

    def prepare(gate, up, down, router, *, quantization):
        pair = len(calls)
        span = slice(pair * 4, (pair + 1) * 4)
        assert quantization == "nvfp4"
        assert torch.equal(gate.mT, checkpoint[_PREFIX + "W_gate_up"][span, :6])
        assert torch.equal(up.mT, checkpoint[_PREFIX + "W_gate_up"][span, 6:])
        assert torch.equal(down.mT, checkpoint[_PREFIX + "W_down"][span])
        assert torch.equal(router, checkpoint[_PREFIX + "router.weight"][span].view(2, 2, 4))
        calls.append(pair)
        return SimpleNamespace(experts=_packed(pair))

    monkeypatch.setattr(pack, "require_flashinfer", lambda: (prepare, None))
    dest = tmp_path / "packed"
    pack.pack_checkpoint(tmp_path, dest, device=torch.device("cpu"))
    assert len(calls) == 8
    dense = dest / "dense"
    mapping = json.loads((dense / _INDEX).read_text())["weight_map"]
    original = json.loads((tmp_path / "base" / _INDEX).read_text())["weight_map"]
    assert mapping == {k: v for k, v in original.items() if not k.endswith((".W_gate_up", ".W_down"))}
    assert (dense / _STATS).read_bytes() == (tmp_path / "base" / _STATS).read_bytes()
    for shard in set(mapping.values()):
        kept = load_file(dense / shard)
        source = load_file(tmp_path / "base" / shard)
        assert kept.keys() == {k for k, v in mapping.items() if v == shard}
        for key, tensor in kept.items():
            torch.testing.assert_close(tensor, source[key], rtol=0, atol=0)
    path = dest / "experts" / "layer-02.safetensors"
    tensors = load_file(path)
    assert len(tensors) == 40
    for pair, offsets in enumerate(nvfp4_stream._offsets(path)):
        assert all(offset % 4096 == 0 for offset in offsets[:-1])
        for part, expected in enumerate(_packed(pair)):
            tensor = tensors[f"{pair}.{part}"]
            assert tensor.dtype == expected.dtype
            assert torch.equal(tensor.view(torch.uint8), expected.view(torch.uint8))
    with pytest.raises(FileExistsError, match="overwrite"):
        pack.pack_checkpoint(tmp_path / "base", dest, device=torch.device("cpu"))


def test_full_size_layout(monkeypatch):
    monkeypatch.setattr(nvfp4_stream, "_flashinfer_build", lambda: "0.7.6.post1@abc123")
    data = pack._expert_header(8)
    assert struct.unpack("<Q", data[:8])[0] == len(data) - 8
    fields = json.loads(data[8:])
    metadata = fields.pop("__metadata__")
    assert metadata["format_version"] == "1"
    assert metadata["flashinfer_build"] == "0.7.6.post1@abc123"
    assert metadata["weight_multiplier"] == "1024"
    assert metadata["scale_block_size"] == "16"
    assert len(fields) == 40
    assert fields["0.4"]["data_offsets"] == [0, 4]
    assert fields["7.4"]["data_offsets"] == [28, 32]
    assert fields["7.3"]["data_offsets"][1] == 8 * (864 * 1024**2 + 4)
    for name, field in fields.items():
        if not name.endswith(".4"):
            assert (len(data) + field["data_offsets"][0]) % 4096 == 0


@pytest.mark.parametrize("existing_empty", [False, True])
def test_interrupted_publication_is_retryable(checkpoint, tmp_path, monkeypatch, existing_empty):
    dest = tmp_path / "packed"
    if existing_empty:
        dest.mkdir()

    def prepare(*args, **kwargs):
        return SimpleNamespace(experts=_packed(0))

    monkeypatch.setattr(pack, "require_flashinfer", lambda: (prepare, None))

    def interrupt(root, target):
        assert root.parent == dest.parent and target == dest
        assert (root / "dense" / _INDEX).is_file()
        assert (root / "experts" / "layer-02.safetensors").is_file()
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(KeyboardInterrupt):
            pack.pack_checkpoint(tmp_path, dest, device=torch.device("cpu"))
    assert not list(tmp_path.glob(".packed-*"))
    assert not dest.exists() or not list(dest.iterdir())
    pack.pack_checkpoint(tmp_path, dest, device=torch.device("cpu"))
    assert (dest / "dense" / _INDEX).is_file()
    assert len(nvfp4_stream._offsets(dest / "experts" / "layer-02.safetensors")) == 8


@pytest.mark.parametrize("failure", ["bound", "layout", "BF16"])
def test_bad_weights_never_publish_cache(failure, checkpoint, tmp_path, monkeypatch):
    def prepare(*args, **kwargs):
        tensors = list(_packed(0))
        if failure == "bound":
            tensors[-1].fill_(float("nan"))
        else:
            tensors[0] = tensors[0].float()
        return SimpleNamespace(experts=tensors)

    if failure == "BF16":
        checkpoint[_PREFIX + "W_down"] = checkpoint[_PREFIX + "W_down"].float()
        save_file(checkpoint, tmp_path / "base" / _SHARD)
    monkeypatch.setattr(pack, "require_flashinfer", lambda: (prepare, None))
    dest = tmp_path / "packed"
    with pytest.raises(ValueError, match=failure):
        pack.pack_checkpoint(tmp_path / "base", dest, device=torch.device("cpu"))
    assert not (dest / "dense").exists()
    assert not (dest / "experts").exists()


@pytest.mark.parametrize("name", ["../escape.safetensors", "missing.safetensors"])
def test_invalid_index(checkpoint, tmp_path, name):
    index = tmp_path / "base" / _INDEX
    data = json.loads(index.read_text())
    data["weight_map"][_PREFIX + "W_down"] = name
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="shard"):
        pack.pack_checkpoint(tmp_path, tmp_path / "packed", device=torch.device("cpu"))
