# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import vllm_omni.diffusion.distributed.utils as dist_utils
from vllm_omni.diffusion.data import DiffusionRequestAbortedError
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.minimax_h3 import adaln_cache as adaln_cache_mod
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


def _assert_matches_dense(
    cache: MiniMaxH3RuntimeAdalnCache,
    arch: MiniMaxH3DiTArchConfig,
    refs,
    t_emb,
    digest: str,
    *,
    expect_warm: bool = False,
):
    projs = {
        name: MiniMaxH3AdalnProj(
            arch, w.shape[0], None, expand_ratio=exp, modality_num=mod, prefix=name, adaln_cache=cache
        )
        for name, (w, _, mod, exp) in refs.items()
    }
    with torch.no_grad():
        cache.prepare(t_emb, digest=digest)
        assert cache._key == digest
        if expect_warm:
            with (
                patch.object(
                    adaln_cache_mod,
                    "safe_open",
                    side_effect=AssertionError("Warm online AdaLN hit must not read checkpoints"),
                ),
                patch.object(
                    cache,
                    "prefill_online_plans",
                    side_effect=AssertionError("Warm online AdaLN hit must not rebuild projections"),
                ),
            ):
                for name, (w, b, mod, exp) in refs.items():
                    assert projs[name].linear is None and list(projs[name].parameters()) == []
                    x = F.linear(F.silu(t_emb).to(torch.bfloat16), w, b).view(
                        t_emb.shape[0] * mod, exp * arch.hidden_size
                    )
                    for a, e in zip(projs[name](t_emb), x.chunk(exp, dim=-1), strict=True):
                        assert torch.equal(a, e)
        else:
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

    # Prefilled entries must be served directly without reading shards or rebuilding plans.
    _assert_matches_dense(cache, arch, refs, t_t2i, "t2i", expect_warm=True)
    _assert_matches_dense(cache, arch, refs, t_edit, "edit", expect_warm=True)

    # clear() drops cached plan tensors but retains checkpoint binding for lazy rebuild.
    cache.clear()
    assert not cache._online_plans
    _assert_matches_dense(cache, arch, refs, t_t2i, "t2i", expect_warm=False)
    _assert_matches_dense(cache, arch, refs, t_t2i, "t2i", expect_warm=True)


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


@pytest.mark.parametrize("tp_size", [1, 2])
def test_online_adaln_prefill_cancellation_stops_subsequent_shard_reads(tmp_path, monkeypatch, tp_size):
    import vllm.distributed as vllm_dist
    import vllm.distributed.parallel_state as vllm_ps

    arch = _small_arch()
    weights, _ = _make_adaln_weights(arch, seed=29)
    shards = {
        "layer0.safetensors": {k: v for k, v in weights.items() if k.startswith("blocks.0.")},
        "layer1.safetensors": {k: v for k, v in weights.items() if k.startswith("blocks.1.")},
        "final.safetensors": {k: v for k, v in weights.items() if k.startswith("final_layer.")},
    }
    for name, shard_weights in shards.items():
        save_file(shard_weights, str(tmp_path / name))

    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)

    if tp_size > 1:
        monkeypatch.setattr(vllm_ps, "model_parallel_is_initialized", lambda: True)
        monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(vllm_ps, "get_tp_group", lambda: SimpleNamespace(cpu_group=object()))
        monkeypatch.setattr(dist_utils.dist, "all_reduce", lambda status, op, group: None)
        monkeypatch.setattr(vllm_dist, "tensor_model_parallel_all_gather", lambda t: t)

    opened: list[str] = []
    real_safe_open = adaln_cache_mod.safe_open

    def tracking_safe_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_safe_open(path, *args, **kwargs)

    cancel_calls = 0

    def cancel_before_layer1():
        nonlocal cancel_calls
        cancel_calls += 1
        # Call 1: before silu_inputs; call 2: before blocks.0; call 3: before blocks.1.
        if cancel_calls == 3:
            raise DiffusionRequestAbortedError("cancelled during cold online prefill")

    monkeypatch.setattr(adaln_cache_mod, "safe_open", tracking_safe_open)
    monkeypatch.setattr(adaln_cache_mod, "check_request_cancellation", cancel_before_layer1)

    with pytest.raises(DiffusionRequestAbortedError, match="cancelled during cold online prefill"):
        cache.prefill_online_plans({"t2i": torch.randn(1, arch.time_embed_dim)})

    assert opened == [str(tmp_path / "layer0.safetensors")]
    assert not cache._online_plans


def test_hwr_warm_hit_initializes_pdd_heads_without_ordinary_sources(tmp_path, monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as dl_mod
    from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, TensorBinding
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
    from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy

    arch = _small_arch()
    weights, _ = _make_adaln_weights(arch, seed=31)
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    shard = transformer_dir / "model-00001-of-00001.safetensors"
    save_file(weights, str(shard))
    (transformer_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard.name for k in weights}}), encoding="utf-8"
    )
    pdd_path = tmp_path / "pdd_heads.safetensors"
    save_file(
        {
            "video_out.weight": torch.randn(2, 16, arch.hidden_size),
            "video_out.bias": torch.randn(2, 16),
        },
        str(pdd_path),
    )

    class _FailDefaultHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_size = arch.hidden_size
            self.output_size = 16
            self.weight = torch.nn.Parameter(torch.empty(16, arch.hidden_size, device="meta"))

        def forward(self, *_a, **_kw):
            pytest.fail("Entered default TP output head instead of fused PDD head")

    cache = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
    final_layer = object.__new__(h3.MiniMaxH3FinalLayer)
    torch.nn.Module.__init__(final_layer)
    final_layer.norm = torch.nn.LayerNorm(arch.hidden_size, elementwise_affine=False)
    final_layer.adaln_proj = MiniMaxH3AdalnProj(
        arch,
        arch.final_adaln_out_features,
        None,
        expand_ratio=2,
        modality_num=1,
        prefix="final_layer.adaln_proj",
        adaln_cache=cache,
    )
    final_layer.pdd_steps = None
    final_layer.video_out = _FailDefaultHead()
    final_layer.audio_out = None
    final_layer.fused_pdd_heads = None

    # Simulate rank 1 under DiT TP2 + text_encoder TP1 on an HWR warm hit:
    # weights_sources has only transformer, so ordinary_sources is empty and load_weights() is skipped.
    source = DiffusersPipelineLoader.ComponentSource("MiniMaxAI/MiniMax-H3-Image", "transformer", None, "transformer.")

    class _Rank1Pipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self._online_adaln = True
            self.model_root = tmp_path
            self.pdd_heads_path = pdd_path
            self.num_steps = 2
            self.weights_sources = [source]
            self.transformer = SimpleNamespace(
                arch=arch, adaln_cache=cache, final_layer=final_layer, post_load_weights=lambda: None
            )
            self.post_load_calls = 0

        on_weight_source_resolved = MiniMaxH3ImagePipeline.on_weight_source_resolved

        def post_load_weights(self):
            self.post_load_calls += 1
            MiniMaxH3ImagePipeline.post_load_weights(self)

        def load_weights(self, *_a, **_kw):
            pytest.fail("Rank 1 has no ordinary sources on HWR warm hit")

    stub = _Rank1Pipeline()
    hwr_plan = HostWeightPlan(
        backing_kind="host_weight_runtime",
        bindings={"transformer.x": TensorBinding("x", "")},
        planned_source_prefixes=frozenset({"transformer."}),
    )
    loader = object.__new__(DiffusersPipelineLoader)
    loader.load_config = SimpleNamespace(use_tqdm_on_load=False, safetensors_load_strategy="lazy")
    loader.od_config = SimpleNamespace(model="MiniMaxAI/MiniMax-H3-Image", dtype=torch.bfloat16)
    loader.parallel_config = SimpleNamespace(
        tensor_parallel_size=2, use_hsdp=False, data_parallel_size=1, sequence_parallel_size=1
    )
    loader.quant_config = None
    loader._force_canonical_load = False

    def fake_resolve_hwr(model, modules, **_kw):
        loader._prepare_hwr_sources(model, SimpleNamespace(dit_names=("transformer",)), (source,))
        return {"plan": hwr_plan}

    monkeypatch.setattr(dl_mod, "resolve_offload", lambda _cfg: OffloadConfig(OffloadStrategy.DISTRIBUTED_LAYER_WISE))
    monkeypatch.setattr(
        dl_mod.ModuleDiscovery,
        "discover",
        staticmethod(lambda _m: SimpleNamespace(dit_names=(), dits=(), encoder_names=(), encoders=())),
    )
    monkeypatch.setattr(loader, "_init_from_load_format", lambda *_a, **_kw: stub)
    monkeypatch.setattr(loader, "_prepare_weights", lambda *_a: (str(transformer_dir), [str(shard)], True))
    monkeypatch.setattr(loader, "_get_checkpoint_adapter", lambda *_a, **_kw: None)
    monkeypatch.setattr(loader, "_resolve_hwr", fake_resolve_hwr)
    monkeypatch.setattr(loader, "_apply_skip_softmax_calibration", lambda _m: None)
    monkeypatch.setattr(loader, "_publish_hwr_after_load", lambda *_a: None)
    monkeypatch.setattr(loader, "_validate_attention_schedule_candidates", lambda _m: None)
    monkeypatch.setattr(loader, "_log_w4a8_fallback_load_summaries", lambda _m: None)
    monkeypatch.setattr(loader, "_attach_offload_startup_state", lambda _m: None)

    loader.load_model("cpu")
    assert stub.post_load_calls == 1
    assert set(cache._online_tensor_files.values()) == {str(shard)}
    assert final_layer.fused_pdd_heads is not None

    # Forward on rank 1 uses the fused PDD head (never touching _FailDefaultHead / TP all_gather).
    t_emb = torch.randn(1, arch.time_embed_dim)
    cache.prepare(t_emb, digest="t2i")
    video, _ = final_layer(
        torch.randn(4, arch.hidden_size),
        t_emb=t_emb,
        inverse_indices=torch.zeros(4, dtype=torch.long),
        pdd_step=1,
    )
    assert video.shape == (4, 16)


def test_ordinary_load_finalizes_post_load_weights_once(monkeypatch):
    import vllm_omni.diffusion.model_loader.diffusers_loader as dl_mod
    from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy

    class _OrdinaryPipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.comfy_image = False
            self.weights_sources = ()
            self.vae = torch.nn.Module()
            self.post_load_calls = 0

        def post_load_weights(self):
            self.post_load_calls += 1

        load_weights = MiniMaxH3ImagePipeline.load_weights

    stub = _OrdinaryPipeline()
    loader = object.__new__(DiffusersPipelineLoader)
    loader.load_config = SimpleNamespace(use_tqdm_on_load=False, safetensors_load_strategy="lazy")
    loader.od_config = SimpleNamespace(model="MiniMaxAI/MiniMax-H3-Image", dtype=torch.bfloat16)
    loader.parallel_config = SimpleNamespace(
        tensor_parallel_size=1, use_hsdp=False, data_parallel_size=1, sequence_parallel_size=1
    )
    loader.quant_config = None
    loader._force_canonical_load = True

    monkeypatch.setattr(dl_mod, "resolve_offload", lambda _cfg: OffloadConfig(OffloadStrategy.NONE))
    monkeypatch.setattr(
        dl_mod.ModuleDiscovery,
        "discover",
        staticmethod(lambda _m: SimpleNamespace(dit_names=(), dits=(), encoder_names=(), encoders=())),
    )
    monkeypatch.setattr(loader, "_init_from_load_format", lambda *_a, **_kw: stub)
    monkeypatch.setattr(loader, "load_weights", lambda model, **_kw: model.load_weights(()))
    monkeypatch.setattr(loader, "_maybe_fuse_distilled_lora", lambda _m: None)
    monkeypatch.setattr(loader, "_process_weights_after_loading", lambda *_a: None)
    monkeypatch.setattr(loader, "_apply_skip_softmax_calibration", lambda _m: None)
    monkeypatch.setattr(loader, "_validate_attention_schedule_candidates", lambda _m: None)
    monkeypatch.setattr(loader, "_log_w4a8_fallback_load_summaries", lambda _m: None)
    monkeypatch.setattr(loader, "_attach_offload_startup_state", lambda _m: None)

    loader.load_model("cpu")
    assert stub.post_load_calls == 1
