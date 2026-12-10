# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import vllm_omni.diffusion.distributed.utils as dist_utils
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.minimax_h3.adaln_cache import MiniMaxH3RuntimeAdalnCache
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj, MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _small_arch() -> MiniMaxH3DiTArchConfig:
    return MiniMaxH3DiTArchConfig(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        attention_head_dim=16,
        ffn_hidden_size=128,
        time_embed_dim=32,
        time_embed_hidden_size=64,
        timestep_input_dim=16,
        text_dim=32,
        adaln_out_features=18 * 64,
        final_adaln_out_features=2 * 64,
        token_refiner_num_layers=1,
        audio_enabled=False,
    )


def _make_adaln_weights(arch: MiniMaxH3DiTArchConfig, *, seed: int = 7):
    torch.manual_seed(seed)
    weights, refs = {}, {}
    specs = [
        *((f"blocks.{i}.adaln_proj", arch.adaln_out_features, 3, 6) for i in range(arch.num_layers)),
        ("final_layer.adaln_proj", arch.final_adaln_out_features, 1, 2),
    ]
    for prefix, out_dim, mod, exp in specs:
        w = torch.randn(out_dim, arch.time_embed_dim, dtype=torch.bfloat16)
        b = torch.randn(out_dim, dtype=torch.bfloat16)
        weights[f"{prefix}.linear.weight"], weights[f"{prefix}.linear.bias"] = w, b
        refs[prefix] = (w, b, mod, exp)
    return weights, refs


def _assert_matches_dense(cache: MiniMaxH3RuntimeAdalnCache, arch: MiniMaxH3DiTArchConfig, refs, t_emb, digest: str):
    projs = {
        name: MiniMaxH3AdalnProj(
            arch, w.shape[0], None, expand_ratio=exp, modality_num=mod, prefix=name, adaln_cache=cache
        )
        for name, (w, _, mod, exp) in refs.items()
    }
    cache.prepare(t_emb, digest=digest)
    for name, (w, b, mod, exp) in refs.items():
        assert projs[name].linear is None and list(projs[name].parameters()) == []
        x = F.linear(F.silu(t_emb).to(torch.bfloat16), w, b).view(t_emb.shape[0] * mod, exp * arch.hidden_size)
        for a, e in zip(projs[name](t_emb), x.chunk(exp, dim=-1), strict=True):
            assert torch.equal(a, e)


def test_online_checkpoint_adaln_matches_dense_and_drops_weights(tmp_path):
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch)
    save_file(weights, str(tmp_path / "model.safetensors"))

    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)
    t_t2i = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)
    t_edit = torch.randn(2, arch.time_embed_dim, dtype=torch.float32)
    cache.prefill_online_plans({"t2i": t_t2i, "edit": t_edit})

    _assert_matches_dense(cache, arch, refs, t_t2i, "t2i")
    _assert_matches_dense(cache, arch, refs, t_edit, "edit")

    # clear() drops cached plan tensors but retains checkpoint binding for lazy rebuild.
    cache.clear()
    assert not cache._online_plans
    _assert_matches_dense(cache, arch, refs, t_t2i, "t2i")


def test_online_adaln_prefers_index_weight_map_over_stale_shards(tmp_path):
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=11)
    good_shard, stale_shard = "model-00001-of-00001.safetensors", "zzz_stale_backup.safetensors"
    save_file(weights, str(tmp_path / good_shard))
    save_file({k: torch.zeros_like(v) for k, v in weights.items()}, str(tmp_path / stale_shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: good_shard for k in weights}}), encoding="utf-8"
    )

    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)
    assert set(cache._online_tensor_files.values()) == {str(tmp_path / good_shard)}
    _assert_matches_dense(cache, arch, refs, torch.randn(1, arch.time_embed_dim), "t2i")

    (tmp_path / "model.safetensors.index.json").unlink()
    with pytest.raises(ValueError, match="Duplicate MiniMax H3 AdaLN weight"):
        cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)


def test_online_adaln_cold_cache_defers_binding_until_loader_resolves(tmp_path, monkeypatch):
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=19)
    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    transformer_dir = tmp_path / "transformer"

    stub = SimpleNamespace(_online_adaln=True, transformer=SimpleNamespace(arch=arch, adaln_cache=cache))
    stub.on_weight_source_resolved = MiniMaxH3ImagePipeline.on_weight_source_resolved.__get__(stub, SimpleNamespace)
    assert not transformer_dir.exists() and not cache._online_tensor_files

    loader = object.__new__(DiffusersPipelineLoader)
    loader.load_config = SimpleNamespace(use_tqdm_on_load=False, safetensors_load_strategy="lazy")
    loader.od_config = SimpleNamespace(enable_multithread_weight_load=False, num_weight_load_threads=1)
    loader.quant_config = None
    loader.counter_before_loading_weights = 0.0

    def fake_prepare_weights(*_args):
        transformer_dir.mkdir(parents=True, exist_ok=True)
        shard = transformer_dir / "model-00001-of-00001.safetensors"
        save_file(weights, str(shard))
        (transformer_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: shard.name for k in weights}}), encoding="utf-8"
        )
        return str(transformer_dir), [str(shard)], True

    monkeypatch.setattr(loader, "_prepare_weights", fake_prepare_weights)
    monkeypatch.setattr(loader, "_get_checkpoint_adapter", lambda *a, **kw: None)
    source = DiffusersPipelineLoader.ComponentSource("MiniMaxAI/MiniMax-H3-Image", "transformer", None, "transformer.")
    assert len(list(loader._get_weights_iterator(source, model=stub))) == len(weights)
    assert cache._online_tensor_files
    _assert_matches_dense(cache, arch, refs, torch.randn(1, arch.time_embed_dim), "t2i")

    # HWR source preparation also notifies with the real checkpoint root & shards
    # (covering both cold start and HWR warm hits whose TensorBinding.file_path is "").
    hwr_cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    hwr_stub = SimpleNamespace(_online_adaln=True, transformer=SimpleNamespace(arch=arch, adaln_cache=hwr_cache))
    hwr_stub.on_weight_source_resolved = MiniMaxH3ImagePipeline.on_weight_source_resolved.__get__(
        hwr_stub, SimpleNamespace
    )
    loader._prepare_hwr_sources(hwr_stub, SimpleNamespace(dit_names=("transformer",)), (source,))
    assert set(hwr_cache._online_tensor_files.values()) == {str(transformer_dir / "model-00001-of-00001.safetensors")}
    _assert_matches_dense(hwr_cache, arch, refs, torch.randn(1, arch.time_embed_dim), "t2i")


@pytest.mark.parametrize("rank", [0, 1])
def test_online_adaln_tp_prefill_syncs_rank_failure_before_all_gather(tmp_path, monkeypatch, rank):
    import vllm.distributed as vllm_dist
    import vllm.distributed.parallel_state as vllm_ps

    arch = _small_arch()
    weights, _ = _make_adaln_weights(arch, seed=23)
    save_file(weights, str(tmp_path / "model.safetensors"))
    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)

    error_group = object()
    monkeypatch.setattr(vllm_ps, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(vllm_ps, "get_tp_group", lambda: SimpleNamespace(cpu_group=error_group))

    real_linear = torch.nn.functional.linear

    def failing_linear(x, w, b):
        if rank == 0:
            raise torch.OutOfMemoryError("CUDA memory exhausted")
        return real_linear(x, w, b)

    sync_calls = 0

    def fake_all_reduce(status, op, group):
        nonlocal sync_calls
        sync_calls += 1
        assert group is error_group
        if sync_calls == 2:
            assert status.item() == (1 if rank == 0 else 0)
            status.fill_(1)

    monkeypatch.setattr(torch.nn.functional, "linear", failing_linear)
    monkeypatch.setattr(dist_utils.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        vllm_dist,
        "tensor_model_parallel_all_gather",
        lambda *a, **kw: pytest.fail("Entered TP all_gather after peer OOM"),
    )
    with pytest.raises(torch.OutOfMemoryError, match="MiniMax H3 online AdaLN failed"):
        cache.prefill_online_plans({"t2i": torch.randn(1, arch.time_embed_dim)})
    assert sync_calls == 2 and not cache._online_plans
