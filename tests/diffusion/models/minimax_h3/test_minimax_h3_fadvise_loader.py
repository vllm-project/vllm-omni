# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Rank-0 lagged posix_fadvise page-cache eviction during weight loading."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _make_sharded_component(root: Path, component: str, shards: dict[str, list[str]]) -> Path:
    comp_dir = root / component
    comp_dir.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        (comp_dir / shard_name).write_bytes(b"placeholder")
        for tensor_name in tensors:
            weight_map[tensor_name] = shard_name
    (comp_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )
    return comp_dir


def _make_stub_pipeline(
    root: Path,
    *,
    dit_rank: int,
    dit_world: int,
    fadvise_lag: int | None,
) -> MiniMaxH3ImagePipeline:
    pipe = object.__new__(MiniMaxH3ImagePipeline)
    pipe._dit_rank = dit_rank
    pipe._dit_world = dit_world
    pipe._dit_group = "dit_group"
    pipe._resolved_weight_roots = {}
    pipe._safetensors_fadvise_lag = fadvise_lag
    pipe.model_root = root
    pipe.weights_sources = []
    pipe.pdd_heads_path = root / "pdd_fused_heads.safetensors"

    class _DummyComponent:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def load_weights(self, weights):
            names = set()
            for name, _tensor in weights:
                self.seen.append(name)
                names.add(name)
            return names

    pipe.transformer = _DummyComponent()
    pipe.text_encoder = _DummyComponent()
    pipe.vae = SimpleNamespace(named_parameters=lambda: [])
    pipe.post_load_weights = lambda: None
    return pipe


def test_build_component_shard_tracker_counts_tensors_per_shard(tmp_path: Path) -> None:
    comp_dir = _make_sharded_component(
        tmp_path,
        "transformer",
        {
            "shard-1.safetensors": ["w0", "w1"],
            "shard-2.safetensors": ["w2"],
        },
    )
    t2s, s_rem = MiniMaxH3ImagePipeline._build_component_shard_tracker([comp_dir])
    assert t2s == {
        "w0": str(comp_dir / "shard-1.safetensors"),
        "w1": str(comp_dir / "shard-1.safetensors"),
        "w2": str(comp_dir / "shard-2.safetensors"),
    }
    assert s_rem == {
        str(comp_dir / "shard-1.safetensors"): 2,
        str(comp_dir / "shard-2.safetensors"): 1,
    }


@pytest.mark.parametrize(
    ("dit_world", "fadvise_lag", "expected_streaming_evictions"),
    [
        (1, 1, ["s0.safetensors", "s1.safetensors", "s2.safetensors"]),
        (2, 0, ["s0.safetensors", "s1.safetensors", "s2.safetensors"]),
        (2, 1, ["s0.safetensors", "s1.safetensors"]),
        (2, 2, ["s0.safetensors"]),
    ],
)
def test_rank0_streaming_eviction_respects_lag_and_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dit_world: int,
    fadvise_lag: int,
    expected_streaming_evictions: list[str],
) -> None:
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise unavailable on this OS")

    _make_sharded_component(
        tmp_path,
        "transformer",
        {
            "s0.safetensors": ["a0", "a1"],
            "s1.safetensors": ["b0"],
            "s2.safetensors": ["c0"],
        },
    )
    pipe = _make_stub_pipeline(tmp_path, dit_rank=0, dit_world=dit_world, fadvise_lag=fadvise_lag)

    streaming_events: list[str] = []
    bulk_events: list[str] = []
    barriers: list[object] = []

    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_single_file_page_cache",
        staticmethod(lambda sp: (streaming_events.append(Path(sp).name), True)[1]),
    )
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_safetensors_page_cache",
        classmethod(lambda cls, dirs: (bulk_events.extend(d.name for d in dirs), len(list(dirs)))[1]),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))

    weights = [
        ("transformer.a0", torch.empty(1)),
        ("transformer.a1", torch.empty(1)),
        ("transformer.b0", torch.empty(1)),
        ("transformer.c0", torch.empty(1)),
    ]
    loaded = pipe.load_weights(weights)

    assert loaded == {"transformer.a0", "transformer.a1", "transformer.b0", "transformer.c0"}
    assert streaming_events == expected_streaming_evictions
    assert barriers == (["dit_group"] if dit_world > 1 else [])
    assert "transformer" in bulk_events


def test_nonzero_rank_never_evicts_page_cache_and_joins_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise unavailable on this OS")

    _make_sharded_component(tmp_path, "transformer", {"s0.safetensors": ["a0"], "s1.safetensors": ["b0"]})
    pipe = _make_stub_pipeline(tmp_path, dit_rank=1, dit_world=2, fadvise_lag=1)

    evictions: list[str] = []
    barriers: list[object] = []
    trimmed: list[bool] = []

    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_single_file_page_cache",
        staticmethod(lambda sp: (evictions.append(sp), True)[1]),
    )
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_safetensors_page_cache",
        classmethod(lambda cls, dirs: (evictions.append("bulk"), 1)[1]),
    )
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_trim_host_heap",
        staticmethod(lambda: trimmed.append(True)),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))

    pipe.load_weights([("transformer.a0", torch.empty(1)), ("transformer.b0", torch.empty(1))])

    assert evictions == []
    assert barriers == ["dit_group"]
    assert trimmed == [True]


def test_fadvise_disabled_when_lag_is_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_sharded_component(tmp_path, "transformer", {"s0.safetensors": ["a0"]})
    pipe = _make_stub_pipeline(tmp_path, dit_rank=0, dit_world=2, fadvise_lag=None)

    evictions: list[str] = []
    barriers: list[object] = []
    monkeypatch.setattr(
        MiniMaxH3ImagePipeline,
        "_evict_single_file_page_cache",
        staticmethod(lambda sp: (evictions.append(sp), True)[1]),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))

    pipe.load_weights([("transformer.a0", torch.empty(1))])

    assert evictions == []
    assert barriers == []
