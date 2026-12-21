# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the MiniMax-H3 dim-0 byte-range striped safetensors loader."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

import vllm_omni.diffusion.model_loader.diffusers_loader as loader_module
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv
from vllm_omni.diffusion.models.minimax_h3.striped_loader import (
    MAX_SAFETENSORS_HEADER_BYTES,
    _pread_exact,
    build_read_plan,
    iter_striped_safetensors,
    order_shards_for_rank,
    parse_safetensors_header,
    should_skip_text_encoder_weight,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _write_raw_safetensors(path: Path, header_obj: object, payload: bytes) -> Path:
    header_bytes = json.dumps(header_obj).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)
    return path


def _write_synthetic_dit_shards(tmp_path: Path) -> tuple[list[Path], dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    shard1_tensors = {
        "blocks.0.adaln_proj.linear.weight": torch.randn(64, 16, dtype=torch.bfloat16),
        "blocks.0.adaln_proj.linear.bias": torch.randn(64, dtype=torch.bfloat16),
        "blocks.0.attn.qkv_proj.weight": torch.randn(96, 32, dtype=torch.bfloat16),
        "blocks.0.attn.out_proj.weight": torch.randn(32, 32, dtype=torch.bfloat16),
        "blocks.0.norm1.weight": torch.randn(32, dtype=torch.bfloat16),
    }
    shard2_tensors = {
        "blocks.0.mlp.fc1.weight": torch.randn(128, 32, dtype=torch.bfloat16),
        "blocks.0.mlp.fc2.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "video_patch_proj.weight": torch.randn(32, 16, dtype=torch.float32),
        "video_patch_proj.bias": torch.randn(32, dtype=torch.float32),
    }
    shard3_tensors = {
        "blocks.1.adaln_proj.linear.weight": torch.randn(64, 16, dtype=torch.bfloat16),
        "blocks.1.attn.qkv_proj.weight": torch.randn(96, 32, dtype=torch.bfloat16),
        "blocks.1.mlp.fc1.weight": torch.randn(128, 32, dtype=torch.bfloat16),
        "final_layer.video_out.weight": torch.randn(16, 32, dtype=torch.float32),
        "final_layer.video_out.bias": torch.randn(16, dtype=torch.float32),
    }
    p1 = tmp_path / "model-00001-of-00003.safetensors"
    p2 = tmp_path / "model-00002-of-00003.safetensors"
    p3 = tmp_path / "model-00003-of-00003.safetensors"
    save_file(shard1_tensors, str(p1))
    save_file(shard2_tensors, str(p2))
    save_file(shard3_tensors, str(p3))
    merged = {**shard1_tensors, **shard2_tensors, **shard3_tensors}
    return [p1, p2, p3], merged


def _write_synthetic_te_shards(tmp_path: Path) -> tuple[list[Path], dict[str, torch.Tensor]]:
    torch.manual_seed(1)
    shard1 = {
        "model.language_model.embed_tokens.weight": torch.randn(128, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.v_proj.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(96, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(96, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(32, 96, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm1.weight": torch.randn(32, dtype=torch.bfloat16),
    }
    shard2 = {
        "model.language_model.layers.49.self_attn.q_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.language_model.layers.49.mlp.gate_proj.weight": torch.randn(96, 32, dtype=torch.bfloat16),
        "model.language_model.layers.50.self_attn.q_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.language_model.layers.50.mlp.gate_proj.weight": torch.randn(96, 32, dtype=torch.bfloat16),
    }
    shard3 = {
        "model.language_model.layers.63.self_attn.q_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.randn(32, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(128, 32, dtype=torch.bfloat16),
    }
    p1 = tmp_path / "model-00001-of-00003.safetensors"
    p2 = tmp_path / "model-00002-of-00003.safetensors"
    p3 = tmp_path / "model-00003-of-00003.safetensors"
    save_file(shard1, str(p1))
    save_file(shard2, str(p2))
    save_file(shard3, str(p3))
    merged = {**shard1, **shard2, **shard3}
    return [p1, p2, p3], merged


def test_parse_safetensors_header_matches_saved_metadata(tmp_path: Path):
    p = tmp_path / "single.safetensors"
    tensors = {
        "a": torch.arange(24, dtype=torch.float32).reshape(4, 6),
        "b": torch.randint(0, 255, (8, 8), dtype=torch.uint8),
        "empty": torch.empty((0, 4), dtype=torch.bfloat16),
    }
    save_file(tensors, str(p), metadata={"format": "pt"})
    data_offset, header = parse_safetensors_header(p)
    assert data_offset > 8
    assert "__metadata__" not in header
    assert set(header.keys()) == {"a", "b", "empty"}
    assert header["a"]["shape"] == [4, 6]
    assert header["a"]["dtype"] == "F32"
    assert header["empty"]["shape"] == [0, 4]


@pytest.mark.parametrize(
    ("raw_bytes", "match"),
    [
        (b"\x01\x02\x03", "too small"),
        (struct.pack("<Q", 0), "Invalid safetensors header size"),
        (struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}", "Invalid safetensors header size"),
        (struct.pack("<Q", 4096) + b"{}", "exceeds file size"),
        (struct.pack("<Q", 3) + b"not", "Malformed safetensors JSON header"),
        (struct.pack("<Q", 2) + b"[]", "must be a JSON object"),
    ],
)
def test_parse_safetensors_header_rejects_malformed_or_oversized_headers(tmp_path: Path, raw_bytes: bytes, match: str):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(raw_bytes)
    with pytest.raises(ValueError, match=match):
        parse_safetensors_header(p)


@pytest.mark.parametrize(
    ("header_obj", "payload", "match"),
    [
        (
            {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}},
            b"\x00" * 8,
            "Out-of-bounds data_offsets",
        ),
        (
            {"a": {"dtype": "F32", "shape": [1], "data_offsets": [-4, 0]}},
            b"\x00" * 4,
            "Out-of-bounds data_offsets",
        ),
        (
            {"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 0]}},
            b"\x00" * 4,
            "Out-of-bounds data_offsets",
        ),
        (
            {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
            b"\x00" * 4,
            "Byte length mismatch",
        ),
        (
            {
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
            },
            b"\x00" * 8,
            "Non-contiguous or overlapping",
        ),
        (
            {
                "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
            },
            b"\x00" * 12,
            "Non-contiguous or overlapping",
        ),
        (
            {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
            b"\x00" * 8,
            "Incomplete safetensors payload",
        ),
        (
            {"lm_head.weight": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}},
            b"\x00" * 4,
            "Out-of-bounds data_offsets",
        ),
    ],
)
def test_parse_safetensors_header_rejects_invalid_data_offsets(
    tmp_path: Path, header_obj: dict[str, object], payload: bytes, match: str
):
    p = _write_raw_safetensors(tmp_path / "bad_offsets.safetensors", header_obj, payload)
    with pytest.raises(ValueError, match=match):
        build_read_plan([p], component="text_encoder", tp_rank=0, tp_size=1)


def test_pread_exact_and_iterator_raise_oserror_on_short_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    p = tmp_path / "short.bin"
    p.write_bytes(b"abcd")

    fd = os.open(str(p), os.O_RDONLY)
    try:
        buf = bytearray(8)
        with memoryview(buf) as mv, pytest.raises(OSError, match="Short read"):
            _pread_exact(fd, mv, 0, chunk_bytes=4)
        monkeypatch.setattr(os, "preadv", None, raising=False)
        with memoryview(buf) as mv, pytest.raises(OSError, match="Short read"):
            _pread_exact(fd, mv, 0, chunk_bytes=4)
    finally:
        os.close(fd)

    shard = tmp_path / "trunc.safetensors"
    save_file({"blocks.0.norm1.weight": torch.randn(32, dtype=torch.float32)}, str(shard))
    plan, _ = build_read_plan([shard], component="transformer", tp_rank=0, tp_size=1)
    os.truncate(shard, plan[0].ranges[0][0] + 16)
    with pytest.raises(OSError, match="Short read"):
        list(iter_striped_safetensors(plan, num_workers=1))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("lm_head.weight", True),
        ("model.language_model.norm.weight", True),
        ("model.language_model.layers.50.mlp.gate_proj.weight", True),
        ("model.language_model.layers.63.self_attn.q_proj.weight", True),
        ("model.language_model.layers.49.mlp.gate_proj.weight", False),
        ("model.language_model.layers.0.self_attn.q_proj.weight", False),
        ("model.language_model.embed_tokens.weight", False),
        ("model.visual.blocks.0.norm1.weight", False),
    ],
)
def test_should_skip_text_encoder_weight(name: str, expected: bool):
    assert should_skip_text_encoder_weight(name, max_layers=50) is expected


def test_order_shards_for_rank_staggering():
    shards = [f"model-{i:05d}-of-00012.safetensors" for i in range(1, 13)]
    shuffled = [shards[5], shards[0], shards[11], *shards[1:5], *shards[6:11]]

    assert order_shards_for_rank(shuffled, tp_rank=0, tp_size=1) == shards
    assert order_shards_for_rank(shuffled, tp_rank=0, tp_size=2) == shards
    assert order_shards_for_rank(shuffled, tp_rank=1, tp_size=2) == list(reversed(shards))

    r0 = order_shards_for_rank(shuffled, tp_rank=0, tp_size=4)
    r1 = order_shards_for_rank(shuffled, tp_rank=1, tp_size=4)
    r2 = order_shards_for_rank(shuffled, tp_rank=2, tp_size=4)
    r3 = order_shards_for_rank(shuffled, tp_rank=3, tp_size=4)
    assert [r0[0], r1[0], r2[0], r3[0]] == [shards[0], shards[3], shards[6], shards[9]]
    assert set(r1) == set(shards) and len(r1) == 12

    with pytest.raises(ValueError):
        order_shards_for_rank(shards, tp_rank=2, tp_size=2)
    with pytest.raises(ValueError):
        order_shards_for_rank(shards, tp_rank=-1, tp_size=2)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_dit_dim0_byte_range_slicing_bit_exact(tmp_path: Path, tp_size: int):
    shards, _ = _write_synthetic_dit_shards(tmp_path)
    reference = {}
    for shard in shards:
        reference.update(load_file(str(shard)))

    for tp_rank in range(tp_size):
        plan, stats = build_read_plan(shards, component="transformer", tp_rank=tp_rank, tp_size=tp_size)
        if tp_size > 1:
            assert stats.read_bytes < stats.total_disk_bytes
            assert stats.num_sliced > 0
        else:
            assert stats.read_bytes == stats.total_disk_bytes
            assert stats.num_sliced == 0

        expected_shard_order = order_shards_for_rank(shards, tp_rank=tp_rank, tp_size=tp_size)
        seen_shards: list[str] = []
        last_offset_by_shard: dict[str, int] = {}
        for spec in plan:
            if not seen_shards or seen_shards[-1] != spec.shard_path:
                seen_shards.append(spec.shard_path)
            off = spec.ranges[0][0]
            if spec.shard_path in last_offset_by_shard:
                assert off >= last_offset_by_shard[spec.shard_path]
            last_offset_by_shard[spec.shard_path] = off
        assert seen_shards == expected_shard_order

        loaded = {
            spec.name: (spec, tensor.clone())
            for spec, tensor in iter_striped_safetensors(plan, num_workers=4, stripe_bytes=4096, stripe_threshold=4096)
        }
        assert set(loaded.keys()) == set(reference.keys())

        for name, (spec, actual) in loaded.items():
            full = reference[name]
            if spec.kind == "full":
                assert torch.equal(actual, full), f"mismatch on full tensor {name}"
            elif spec.kind == "dim0":
                chunk = full.shape[0] // tp_size
                expected = full[tp_rank * chunk : (tp_rank + 1) * chunk]
                assert torch.equal(actual, expected), f"mismatch on dim0 tensor {name}"
            elif spec.kind == "dim0_halves":
                half = full.shape[0] // 2
                part = half // tp_size
                expected = torch.cat(
                    [
                        full[tp_rank * part : (tp_rank + 1) * part],
                        full[half + tp_rank * part : half + (tp_rank + 1) * part],
                    ],
                    dim=0,
                )
                assert torch.equal(actual, expected), f"mismatch on dim0_halves tensor {name}"
            elif spec.kind == "grouped_qkv_dim0":
                total_heads, head_dim = 4, 8
                local_heads = total_heads // tp_size
                reordered_slice = _reorder_grouped_qkv_to_qkv(
                    actual, num_query_groups=local_heads, heads_per_group=1, head_dim=head_dim
                )
                reordered_full = _reorder_grouped_qkv_to_qkv(
                    full, num_query_groups=total_heads, heads_per_group=1, head_dim=head_dim
                )
                q_full, k_full, v_full = reordered_full.chunk(3, dim=0)
                h_span = local_heads * head_dim
                expected = torch.cat(
                    [
                        q_full[tp_rank * h_span : (tp_rank + 1) * h_span],
                        k_full[tp_rank * h_span : (tp_rank + 1) * h_span],
                        v_full[tp_rank * h_span : (tp_rank + 1) * h_span],
                    ],
                    dim=0,
                )
                assert torch.equal(reordered_slice, expected), f"mismatch on grouped_qkv_dim0 tensor {name}"


@pytest.mark.parametrize("tp_size", [1, 2])
def test_text_encoder_skips_unused_layers_and_slices_dim0_bit_exact(tmp_path: Path, tp_size: int):
    shards, _ = _write_synthetic_te_shards(tmp_path)
    reference = {}
    for shard in shards:
        reference.update(load_file(str(shard)))

    expected_skipped = {
        "model.language_model.layers.50.self_attn.q_proj.weight",
        "model.language_model.layers.50.mlp.gate_proj.weight",
        "model.language_model.layers.63.self_attn.q_proj.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    }
    expected_skipped_bytes = sum(reference[k].numel() * reference[k].element_size() for k in expected_skipped)

    for tp_rank in range(tp_size):
        plan, stats = build_read_plan(shards, component="text_encoder", tp_rank=tp_rank, tp_size=tp_size)
        assert stats.num_skipped == len(expected_skipped)
        assert stats.skipped_bytes == expected_skipped_bytes
        assert stats.num_shards_total == 3
        assert stats.num_shards_read == 2

        collected = {spec.name: (spec, tensor) for spec, tensor in iter_striped_safetensors(plan, num_workers=2)}
        assert set(collected.keys()) == set(reference.keys()) - expected_skipped

        for name, (spec, actual) in collected.items():
            full = reference[name]
            if spec.kind == "dim0":
                chunk = full.shape[0] // tp_size
                expected = full[tp_rank * chunk : (tp_rank + 1) * chunk]
                assert torch.equal(actual, expected), f"mismatch on text_encoder dim0 {name}"
            else:
                assert torch.equal(actual, full), f"mismatch on text_encoder full {name}"


def test_skip_names_and_empty_tensor_and_single_worker(tmp_path: Path):
    p = tmp_path / "model.safetensors"
    tensors = {
        "blocks.0.adaln_proj.linear.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        "blocks.0.norm1.weight": torch.randn(16, dtype=torch.bfloat16),
        "empty_tensor": torch.empty((0, 8), dtype=torch.float32),
    }
    save_file(tensors, str(p))
    ref = load_file(str(p))

    plan, stats = build_read_plan(
        [p],
        component="transformer",
        tp_rank=0,
        tp_size=2,
        skip_names={"blocks.0.adaln_proj.linear.weight"},
    )
    assert stats.num_skipped == 1
    assert stats.skipped_bytes == ref["blocks.0.adaln_proj.linear.weight"].nbytes

    out = {spec.name: tensor for spec, tensor in iter_striped_safetensors(plan, num_workers=1)}
    assert set(out.keys()) == {"blocks.0.norm1.weight", "empty_tensor"}
    assert torch.equal(out["blocks.0.norm1.weight"], ref["blocks.0.norm1.weight"])
    assert out["empty_tensor"].shape == (0, 8)
    assert out["empty_tensor"].dtype == torch.float32


def test_striped_multi_megabyte_tensor_bit_exact(tmp_path: Path):
    p = tmp_path / "large.safetensors"
    torch.manual_seed(42)
    big = torch.randn(4096, 3072, dtype=torch.bfloat16)
    save_file({"blocks.0.mlp.fc1.weight": big}, str(p))
    ref = load_file(str(p))["blocks.0.mlp.fc1.weight"]

    plan_tp1, _ = build_read_plan([p], component="transformer", tp_rank=0, tp_size=1)
    loaded_tp1 = list(iter_striped_safetensors(plan_tp1, num_workers=8))
    assert len(loaded_tp1) == 1
    assert torch.equal(loaded_tp1[0][1], ref)

    for rank in (0, 1):
        plan_tp2, stats_tp2 = build_read_plan([p], component="transformer", tp_rank=rank, tp_size=2)
        assert stats_tp2.read_bytes == stats_tp2.total_disk_bytes // 2
        spec, actual = next(iter_striped_safetensors(plan_tp2, num_workers=8, stripe_bytes=4 * 1024 * 1024))
        assert spec.kind == "dim0_halves"
        expected = torch.cat(
            [
                ref[rank * 1024 : (rank + 1) * 1024],
                ref[2048 + rank * 1024 : 2048 + (rank + 1) * 1024],
            ],
            dim=0,
        )
        assert torch.equal(actual, expected)


def test_streaming_buffer_recycling_and_drop_page_cache(tmp_path: Path):
    p = tmp_path / "many.safetensors"
    torch.manual_seed(7)
    tensors = {f"blocks.{i}.norm1.weight": torch.randn(1024, dtype=torch.bfloat16) for i in range(24)}
    save_file(tensors, str(p))
    ref = load_file(str(p))

    plan, _ = build_read_plan([p], component="transformer", tp_rank=0, tp_size=1)
    seen = 0
    for spec, tensor in iter_striped_safetensors(plan, num_workers=4, max_inflight=2, drop_page_cache=True):
        assert torch.equal(tensor, ref[spec.name])
        seen += 1
    assert seen == len(tensors)


def test_diffusers_loader_custom_iterator_hook_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

    sub = tmp_path / "transformer"
    sub.mkdir()
    p = sub / "model.safetensors"
    w = torch.randn(8, 8, dtype=torch.bfloat16)
    save_file({"blocks.0.norm1.weight": w}, str(p))

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, tuple[str, ...], int]] = []

        def build_safetensors_weights_iterator(self, prefix: str, weight_files: tuple[str, ...], *, num_threads: int):
            self.calls.append((prefix, weight_files, num_threads))
            plan, _ = build_read_plan(weight_files, component="transformer", tp_rank=0, tp_size=1)
            return ((spec.name, tensor) for spec, tensor in iter_striped_safetensors(plan, num_workers=1))

    def _make_loader(
        *,
        quant_config=None,
        lora_application="runtime",
        strategy=None,
        enable_multithread=True,
    ):
        od_config = SimpleNamespace(
            quantization_config=quant_config,
            parallel_config=SimpleNamespace(),
            enable_multithread_weight_load=enable_multithread,
            num_weight_load_threads=4,
            lora_application=lora_application,
        )
        return DiffusersPipelineLoader(LoadConfig(safetensors_load_strategy=strategy), od_config)

    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path=str(tmp_path),
        subfolder="transformer",
        revision=None,
        prefix="transformer.",
        fall_back_to_pt=False,
    )

    for strategy in (None, "lazy"):
        model = _FakeModel()
        items = list(_make_loader(strategy=strategy)._get_weights_iterator(source, model=model))
        assert len(model.calls) == 1
        assert model.calls[0][0] == "transformer."
        assert len(items) == 1 and items[0][0] == "transformer.blocks.0.norm1.weight"
        assert torch.equal(items[0][1], w)

    for strategy in ("eager", "prefetch"):
        model_mt = _FakeModel()
        items_mt = list(
            _make_loader(strategy=strategy, enable_multithread=True)._get_weights_iterator(source, model=model_mt)
        )
        assert model_mt.calls == []
        assert len(items_mt) == 1 and torch.equal(items_mt[0][1], w)

        seen_strategies: list[str | None] = []

        def _spy_safetensors_iter(files, use_tqdm, load_strategy=None):
            seen_strategies.append(load_strategy)
            return iter([("blocks.0.norm1.weight", w)])

        monkeypatch.setattr(loader_module, "safetensors_weights_iterator", _spy_safetensors_iter)
        model_single = _FakeModel()
        items_single = list(
            _make_loader(strategy=strategy, enable_multithread=False)._get_weights_iterator(source, model=model_single)
        )
        assert model_single.calls == []
        assert seen_strategies == [strategy]
        assert len(items_single) == 1 and torch.equal(items_single[0][1], w)

    model_lora = _FakeModel()
    items_lora = list(_make_loader(lora_application="startup-merge")._get_weights_iterator(source, model=model_lora))
    assert model_lora.calls == []
    assert len(items_lora) == 1 and torch.equal(items_lora[0][1], w)

    model_quant = _FakeModel()
    items_quant = list(_make_loader(quant_config=object())._get_weights_iterator(source, model=model_quant))
    assert model_quant.calls == []
    assert len(items_quant) == 1 and torch.equal(items_quant[0][1], w)

    model_pat = _FakeModel()
    source_pat = DiffusersPipelineLoader.ComponentSource(
        model_or_path=str(tmp_path),
        subfolder="transformer",
        revision=None,
        prefix="transformer.",
        fall_back_to_pt=False,
        weight_name_patterns=("*.norm1.*",),
    )
    items_pat = list(_make_loader()._get_weights_iterator(source_pat, model=model_pat))
    assert model_pat.calls == []
    assert len(items_pat) == 1 and torch.equal(items_pat[0][1], w)


def test_h3_pipeline_builder_respects_num_weight_load_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as pipeline_module
    from vllm_omni.diffusion.models.minimax_h3.striped_loader import DEFAULT_NUM_WORKERS

    sub = tmp_path / "transformer"
    sub.mkdir()
    p = sub / "model.safetensors"
    w = torch.randn(8, 8, dtype=torch.bfloat16)
    save_file({"blocks.0.norm1.weight": w}, str(p))

    pipeline = pipeline_module.MiniMaxH3ImagePipeline.__new__(pipeline_module.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._online_adaln = False
    pipeline._transformer_quant_config = None
    pipeline._striped_pre_sliced = {}
    pipeline.transformer = torch.nn.Module()
    pipeline.transformer._diffusers_weights = False

    seen_workers: list[int] = []
    real_iter = pipeline_module.iter_striped_safetensors

    def _spy_iter(plan, *, num_workers, **kwargs):
        seen_workers.append(num_workers)
        return real_iter(plan, num_workers=num_workers, **kwargs)

    monkeypatch.setattr(pipeline_module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(pipeline_module, "iter_striped_safetensors", _spy_iter)

    od_config = SimpleNamespace(
        quantization_config=None,
        parallel_config=SimpleNamespace(),
        enable_multithread_weight_load=True,
        num_weight_load_threads=4,
        lora_application="runtime",
    )
    loader = DiffusersPipelineLoader(LoadConfig(), od_config)
    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path=str(tmp_path),
        subfolder="transformer",
        revision=None,
        prefix="transformer.",
        fall_back_to_pt=False,
    )

    items = list(loader._get_weights_iterator(source, model=pipeline))
    assert seen_workers == [4]
    assert len(items) == 1 and items[0][0] == "transformer.blocks.0.norm1.weight"
    assert torch.equal(items[0][1], w)

    seen_workers.clear()
    assert list(pipeline.build_safetensors_weights_iterator("transformer.", (str(p),), num_threads=None) or [])
    assert list(pipeline.build_safetensors_weights_iterator("transformer.", (str(p),), num_threads=0) or [])
    assert seen_workers == [DEFAULT_NUM_WORKERS, DEFAULT_NUM_WORKERS]


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_text_encoder_pre_sliced_dim0_load_matches_canonical_tp2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tp_rank: int
):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLTextConfig,
        Qwen3VLVisionConfig,
    )

    from vllm_omni.diffusion.models.minimax_h3 import encoder as encoder_module
    from vllm_omni.diffusion.models.minimax_h3.striped_loader import discover_text_encoder_dim0_targets

    hidden, intermediate, n_heads, n_kv_heads, head_dim, vocab = 64, 128, 4, 2, 16, 128
    cfg = Qwen3VLConfig(
        text_config=Qwen3VLTextConfig(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_hidden_layers=2,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=128,
        ).to_dict(),
        vision_config=Qwen3VLVisionConfig(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            num_position_embeddings=16,
            out_hidden_size=hidden,
        ).to_dict(),
    )
    group = SimpleNamespace(rank_in_group=tp_rank, world_size=2)
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: cfg))
    monkeypatch.setattr(encoder_module, "MiniMaxH3Qwen3VLVisionModel", lambda c: torch.nn.Identity())
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", group)
    enc_ref = encoder_module.MiniMaxH3Qwen3VLEncoder(
        "unused", device=torch.device("cpu"), load_model=True, encoder_group=group
    )
    enc_opt = encoder_module.MiniMaxH3Qwen3VLEncoder(
        "unused", device=torch.device("cpu"), load_model=True, encoder_group=group
    )

    torch.manual_seed(123)
    ckpt: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.randn(hidden, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
    }
    for i in range(2):
        p = f"model.language_model.layers.{i}"
        ckpt[f"{p}.input_layernorm.weight"] = torch.randn(hidden, dtype=torch.bfloat16)
        ckpt[f"{p}.post_attention_layernorm.weight"] = torch.randn(hidden, dtype=torch.bfloat16)
        ckpt[f"{p}.self_attn.q_norm.weight"] = torch.randn(head_dim, dtype=torch.bfloat16)
        ckpt[f"{p}.self_attn.k_norm.weight"] = torch.randn(head_dim, dtype=torch.bfloat16)
        ckpt[f"{p}.self_attn.q_proj.weight"] = torch.randn(n_heads * head_dim, hidden, dtype=torch.bfloat16)
        ckpt[f"{p}.self_attn.k_proj.weight"] = torch.randn(n_kv_heads * head_dim, hidden, dtype=torch.bfloat16)
        ckpt[f"{p}.self_attn.v_proj.weight"] = torch.randn(n_kv_heads * head_dim, hidden, dtype=torch.bfloat16)
        ckpt[f"{p}.self_attn.o_proj.weight"] = torch.randn(hidden, n_heads * head_dim, dtype=torch.bfloat16)
        ckpt[f"{p}.mlp.gate_proj.weight"] = torch.randn(intermediate, hidden, dtype=torch.bfloat16)
        ckpt[f"{p}.mlp.up_proj.weight"] = torch.randn(intermediate, hidden, dtype=torch.bfloat16)
        ckpt[f"{p}.mlp.down_proj.weight"] = torch.randn(hidden, intermediate, dtype=torch.bfloat16)

    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file(ckpt, str(shard))

    enc_ref.load_weights(load_file(str(shard)).items())

    dim0_names = discover_text_encoder_dim0_targets(enc_opt)
    plan, stats = build_read_plan(
        [shard], component="text_encoder", tp_rank=tp_rank, tp_size=2, max_te_layers=50, dim0_names=dim0_names
    )
    assert stats.num_skipped == 2
    assert stats.num_sliced == len(dim0_names)
    pre_sliced = frozenset(spec.name for spec in plan if spec.kind != "full")
    enc_opt.load_weights(
        ((spec.name, tensor) for spec, tensor in iter_striped_safetensors(plan, num_workers=2)),
        pre_sliced_dim0=pre_sliced,
    )

    ref_params = dict(enc_ref.named_parameters())
    opt_params = dict(enc_opt.named_parameters())
    assert set(ref_params.keys()) == set(opt_params.keys())
    for name in ref_params:
        assert torch.equal(opt_params[name], ref_params[name]), f"TP2 mismatch on {name}"
