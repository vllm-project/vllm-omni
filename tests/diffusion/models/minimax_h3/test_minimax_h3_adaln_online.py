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


def _dense_ref(
    t_emb: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    modality_num: int,
    expand_ratio: int,
    hidden: int,
):
    x = F.linear(F.silu(t_emb).to(torch.bfloat16), w, b)
    x = x.view(x.shape[0] * modality_num, expand_ratio * hidden)
    return tuple(x.chunk(expand_ratio, dim=-1))


def _make_adaln_weights(arch: MiniMaxH3DiTArchConfig, *, seed: int = 7):
    torch.manual_seed(seed)
    block_out = arch.adaln_out_features
    final_out = arch.final_adaln_out_features
    weights = {}
    refs = {}
    for layer in range(arch.num_layers):
        prefix = f"blocks.{layer}.adaln_proj"
        w = torch.randn(block_out, arch.time_embed_dim, dtype=torch.bfloat16)
        b = torch.randn(block_out, dtype=torch.bfloat16)
        weights[f"{prefix}.linear.weight"] = w
        weights[f"{prefix}.linear.bias"] = b
        refs[prefix] = (w, b, 3, 6)

    final_prefix = "final_layer.adaln_proj"
    fw = torch.randn(final_out, arch.time_embed_dim, dtype=torch.bfloat16)
    fb = torch.randn(final_out, dtype=torch.bfloat16)
    weights[f"{final_prefix}.linear.weight"] = fw
    weights[f"{final_prefix}.linear.bias"] = fb
    refs[final_prefix] = (fw, fb, 1, 2)
    return weights, refs


def _make_online_projs(arch: MiniMaxH3DiTArchConfig, cache: MiniMaxH3RuntimeAdalnCache):
    projs = {
        f"blocks.{layer}.adaln_proj": MiniMaxH3AdalnProj(
            arch,
            arch.adaln_out_features,
            None,
            expand_ratio=6,
            modality_num=3,
            prefix=f"blocks.{layer}.adaln_proj",
            adaln_cache=cache,
        )
        for layer in range(arch.num_layers)
    }
    projs["final_layer.adaln_proj"] = MiniMaxH3AdalnProj(
        arch,
        arch.final_adaln_out_features,
        None,
        expand_ratio=2,
        modality_num=1,
        prefix="final_layer.adaln_proj",
        adaln_cache=cache,
    )
    return projs


def test_online_checkpoint_adaln_matches_dense_and_drops_weights(tmp_path):
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch)
    save_file(weights, str(tmp_path / "model.safetensors"))

    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)
    online_projs = _make_online_projs(arch, cache)

    # Zero weights retained inside any online AdaLN module.
    for proj in online_projs.values():
        assert proj.linear is None
        assert list(proj.parameters()) == []

    # Check both T2I (M=1) and Edit (M=2) plans match dense projection bit-for-bit.
    t_t2i = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)
    t_edit = torch.randn(2, arch.time_embed_dim, dtype=torch.float32)
    cache.prefill_online_plans({"t2i": t_t2i, "edit": t_edit})

    for digest, t_emb in (("t2i", t_t2i), ("edit", t_edit)):
        cache.prepare(t_emb, digest=digest)
        for name, (w, b, mod, exp) in refs.items():
            expected = _dense_ref(t_emb, w, b, mod, exp, arch.hidden_size)
            actual = online_projs[name](t_emb)
            assert len(actual) == len(expected)
            for a, e in zip(actual, expected, strict=True):
                assert torch.equal(a, e)

    # clear() drops cached plan tensors but retains checkpoint binding for lazy rebuild.
    cache.clear()
    assert not cache._online_plans
    cache.prepare(t_t2i, digest="t2i")
    for name, (w, b, mod, exp) in refs.items():
        expected = _dense_ref(t_t2i, w, b, mod, exp, arch.hidden_size)
        actual = online_projs[name](t_t2i)
        for a, e in zip(actual, expected, strict=True):
            assert torch.equal(a, e)


def test_online_adaln_prefers_index_weight_map_over_stale_shards(tmp_path):
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=11)
    good_shard = "model-00001-of-00001.safetensors"
    stale_shard = "zzz_stale_backup.safetensors"

    save_file(weights, str(tmp_path / good_shard))
    stale_weights = {k: torch.zeros_like(v) for k, v in weights.items()}
    save_file(stale_weights, str(tmp_path / stale_shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: good_shard for k in weights}}),
        encoding="utf-8",
    )

    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)
    assert set(cache._online_tensor_files.values()) == {str(tmp_path / good_shard)}

    online_projs = _make_online_projs(arch, cache)
    t_emb = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)
    cache.prefill_online_plans({"t2i": t_emb})
    cache.prepare(t_emb, digest="t2i")
    for name, (w, b, mod, exp) in refs.items():
        expected = _dense_ref(t_emb, w, b, mod, exp, arch.hidden_size)
        actual = online_projs[name](t_emb)
        for a, e in zip(actual, expected, strict=True):
            assert torch.equal(a, e)

    # Without an index, duplicate AdaLN keys across shards must fail closed.
    (tmp_path / "model.safetensors.index.json").unlink()
    with pytest.raises(ValueError, match="Duplicate MiniMax H3 AdaLN weight"):
        cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)


def test_online_adaln_cold_cache_defers_binding_until_loader_resolves(tmp_path, monkeypatch):
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=19)
    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    transformer_dir = tmp_path / "transformer"
    assert not transformer_dir.exists()

    # Pipeline starts with no transformer shards downloaded yet (cold HF cache).
    stub_pipeline = SimpleNamespace(
        _online_adaln=True,
        _online_transformer_source=None,
        transformer=SimpleNamespace(arch=arch, adaln_cache=cache),
    )
    stub_pipeline.on_weight_source_resolved = MiniMaxH3ImagePipeline.on_weight_source_resolved.__get__(
        stub_pipeline, SimpleNamespace
    )
    assert not cache.has_online_checkpoint()

    loader = object.__new__(DiffusersPipelineLoader)
    loader.load_config = SimpleNamespace(use_tqdm_on_load=False, safetensors_load_strategy="lazy")
    loader.od_config = SimpleNamespace(enable_multithread_weight_load=False, num_weight_load_threads=1)
    loader.quant_config = None
    loader.counter_before_loading_weights = 0.0

    def fake_prepare_weights(model_name_or_path, subfolder, revision, fall_back_to_pt, allow_patterns_overrides):
        transformer_dir.mkdir(parents=True, exist_ok=True)
        shard = transformer_dir / "model-00001-of-00001.safetensors"
        save_file(weights, str(shard))
        (transformer_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: shard.name for k in weights}}),
            encoding="utf-8",
        )
        return str(transformer_dir), [str(shard)], True

    monkeypatch.setattr(loader, "_prepare_weights", fake_prepare_weights)
    monkeypatch.setattr(loader, "_get_checkpoint_adapter", lambda *args, **kwargs: None)

    source = DiffusersPipelineLoader.ComponentSource(
        model_or_path="MiniMaxAI/MiniMax-H3-Image",
        subfolder="transformer",
        revision=None,
        prefix="transformer.",
        fall_back_to_pt=False,
    )
    loaded_names = [name for name, _ in loader._get_weights_iterator(source, model=stub_pipeline)]
    assert len(loaded_names) == len(weights)
    assert cache.has_online_checkpoint()

    online_projs = _make_online_projs(arch, cache)
    t_emb = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)
    cache.prefill_online_plans({"t2i": t_emb})
    cache.prepare(t_emb, digest="t2i")
    for name, (w, b, mod, exp) in refs.items():
        expected = _dense_ref(t_emb, w, b, mod, exp, arch.hidden_size)
        actual = online_projs[name](t_emb)
        for a, e in zip(actual, expected, strict=True):
            assert torch.equal(a, e)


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

    monkeypatch.setattr(torch.nn.functional, "linear", failing_linear)

    sync_calls = 0

    def fake_all_reduce(status, op, group):
        nonlocal sync_calls
        sync_calls += 1
        assert group is error_group
        if sync_calls == 1:
            # Pre-loop silu_inputs stage succeeds on both ranks.
            assert status.item() == 0
            return
        # Layer 0 projection stage: rank 0 hit OOM, rank 1 succeeded locally.
        assert status.item() == (1 if rank == 0 else 0)
        status.fill_(1)

    def fail_all_gather(*args, **kwargs):
        pytest.fail("A rank entered TP all_gather after a peer ran out of memory")

    monkeypatch.setattr(dist_utils.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(vllm_dist, "tensor_model_parallel_all_gather", fail_all_gather)

    t_emb = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)
    with pytest.raises(torch.OutOfMemoryError, match="MiniMax H3 online AdaLN failed"):
        cache.prefill_online_plans({"t2i": t_emb})
    assert sync_calls == 2
    assert not cache._online_plans
