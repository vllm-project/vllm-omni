# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import json
import threading
import weakref
from collections.abc import Mapping
from types import SimpleNamespace
from typing import cast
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


@pytest.mark.parametrize(
    ("dev_type", "dev_index"),
    [("npu", None), ("npu", 1), ("musa", 0), ("xpu", None), ("privateuseone", 0)],
)
def test_online_adaln_non_cuda_device_stages_via_cpu_safe_open(tmp_path, monkeypatch, dev_type, dev_index):
    """Verify non-CUDA devices open safetensors on CPU and reconstruct exact TP2 projections."""
    import vllm.distributed as vllm_dist
    import vllm.distributed.parallel_state as vllm_ps

    class _CpuGroupHolder:
        def __init__(self) -> None:
            self.cpu_group = object()

    class _FakeAcceleratorDevice:
        def __init__(self, kind: str, index: int | None) -> None:
            self.type = kind
            self.index = index

        def __str__(self) -> str:
            return f"{self.type}:{self.index}" if self.index is not None else self.type

    fake_dev = _FakeAcceleratorDevice(dev_type, dev_index)

    class _AcceleratorProxyTensor:
        def __init__(self, inner: torch.Tensor) -> None:
            self._inner = inner
            self.requires_grad = inner.requires_grad

        @property
        def device(self) -> _FakeAcceleratorDevice:
            return fake_dev

        @property
        def shape(self) -> torch.Size:
            return self._inner.shape

        def detach(self) -> torch.Tensor:
            return self._inner.detach()

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else dict(kwargs)
            unwrapped = tuple(a._inner if isinstance(a, cls) else a for a in args)
            return func(*unwrapped, **kwargs)

    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=37)
    weights_fp32 = {name: tensor.to(torch.float32) for name, tensor in weights.items()}
    save_file(weights_fp32, str(tmp_path / "model.safetensors"))

    opened_devices: list[str] = []
    real_safe_open = adaln_cache_mod.safe_open

    def strict_safe_open(path, *, framework="pt", device="cpu"):
        opened_devices.append(str(device))
        if device != "cpu":
            raise RuntimeError(f"Non-CUDA accelerator must open safetensors on CPU, got {device!r}")
        return real_safe_open(path, framework=framework, device=device)

    active_rank = 0
    recorded_transfers: dict[int, list[tuple[str, int | None, torch.dtype | None, tuple[int, ...]]]] = {0: [], 1: []}
    real_to = torch.Tensor.to

    def proxy_aware_to(self: torch.Tensor, *args, **kwargs):
        target_dev = kwargs.get("device", args[0] if args else None)
        if isinstance(target_dev, _FakeAcceleratorDevice):
            target_dt = kwargs.get("dtype", args[1] if len(args) > 1 else None)
            recorded_transfers[active_rank].append((target_dev.type, target_dev.index, target_dt, tuple(self.shape)))
            if "device" in kwargs:
                kwargs = {**kwargs, "device": torch.device("cpu")}
            else:
                args = (torch.device("cpu"), *args[1:])
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(adaln_cache_mod, "safe_open", strict_safe_open)
    monkeypatch.setattr(adaln_cache_mod.torch, "is_autocast_enabled", lambda _dt: False)
    monkeypatch.setattr(adaln_cache_mod.torch, "get_autocast_dtype", lambda _dt: torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "to", proxy_aware_to)
    monkeypatch.setattr(vllm_ps, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm_ps, "get_tp_group", lambda: _CpuGroupHolder())
    monkeypatch.setattr(dist_utils.dist, "all_reduce", lambda status, op, group: None)

    t_cpu = torch.randn(2, arch.time_embed_dim, dtype=torch.float32)
    t_accel = _AcceleratorProxyTensor(t_cpu)
    embeddings = cast(Mapping[str, torch.Tensor], {"t2i": t_accel})

    rank0_shards: dict[str, torch.Tensor] = {}
    rank1_shards: dict[str, torch.Tensor] = {}
    expected_shapes = [
        (arch.adaln_out_features // 2, arch.time_embed_dim),
        (arch.adaln_out_features // 2,),
        (arch.adaln_out_features // 2, arch.time_embed_dim),
        (arch.adaln_out_features // 2,),
        (arch.final_adaln_out_features // 2, arch.time_embed_dim),
        (arch.final_adaln_out_features // 2,),
    ]

    with torch.no_grad():
        for rank, bucket in ((0, rank0_shards), (1, rank1_shards)):
            active_rank = rank
            monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_rank", lambda r=rank: r)

            def record_shard(out: torch.Tensor, b=bucket) -> torch.Tensor:
                b[f"call_{len(b)}"] = out
                return out

            monkeypatch.setattr(vllm_dist, "tensor_model_parallel_all_gather", record_shard)
            c = MiniMaxH3RuntimeAdalnCache(online_checkpoint=True)
            c.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)
            c.prefill_online_plans(embeddings)
            assert len(recorded_transfers[rank]) == len(expected_shapes)
            assert [shape for *_meta, shape in recorded_transfers[rank]] == expected_shapes
            assert all(
                (dt_type, dt_idx, dt) == (dev_type, dev_index, torch.bfloat16)
                for dt_type, dt_idx, dt, _shape in recorded_transfers[rank]
            )

        assert opened_devices and set(opened_devices) == {"cpu"}
        prefixes = [
            *(f"blocks.{i}.adaln_proj" for i in range(arch.num_layers)),
            "final_layer.adaln_proj",
        ]
        silu_bf16 = F.silu(t_cpu).to(torch.bfloat16)
        for idx, prefix in enumerate(prefixes):
            w, b, _, _ = refs[prefix]
            gathered = torch.cat((rank0_shards[f"call_{idx}"], rank1_shards[f"call_{idx}"]), dim=-1)
            expected = F.linear(silu_bf16, w, b)
            assert torch.equal(gathered, expected)


def test_online_adaln_cold_prefill_and_cyclic_budget_avoid_overshoot(tmp_path, monkeypatch):
    """Verify static row sizing bounds cold prefill and transient lifecycle without overshoot."""
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=41)
    save_file(weights, str(tmp_path / "model.safetensors"))

    one_plan_bytes = (arch.num_layers * arch.adaln_out_features + arch.final_adaln_out_features) * 2
    budget_for_two = 2 * one_plan_bytes

    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=budget_for_two, online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)
    assert cache._online_row_bytes == one_plan_bytes

    open_count = 0
    real_safe_open = adaln_cache_mod.safe_open

    def counting_safe_open(path, *args, **kwargs):
        nonlocal open_count
        open_count += 1
        return real_safe_open(path, *args, **kwargs)

    ref_weight_ids = {id(w) for w, *_ in refs.values()}
    cache_linear_calls = 0
    real_linear = torch.nn.functional.linear

    def counting_linear(x, w, b=None):
        nonlocal cache_linear_calls
        if id(w) not in ref_weight_ids:
            cache_linear_calls += 1
        return real_linear(x, w, b)

    monkeypatch.setattr(adaln_cache_mod, "safe_open", counting_safe_open)
    monkeypatch.setattr(torch.nn.functional, "linear", counting_linear)

    steps = {f"s{i}": torch.randn(1, arch.time_embed_dim, dtype=torch.float32) for i in range(4)}
    with torch.no_grad():
        cache.prefill_online_plans(steps)
    assert cache._online_bytes == budget_for_two
    assert len(cache._online_plans) == 2
    assert cache._online_transient is None
    assert open_count == 1
    assert cache_linear_calls == 2 * (arch.num_layers + 1)

    for idx, (digest, emb) in enumerate(steps.items()):
        _assert_matches_dense(cache, arch, refs, emb, digest, expect_warm=(idx < 2))
        assert cache._online_bytes <= budget_for_two
    assert open_count == 3
    assert cache_linear_calls == 4 * (arch.num_layers + 1)
    assert cache._online_transient is not None and cache._online_transient[0][0] == "s3"

    cache.release_online_transient()
    assert cache._online_transient is None
    assert cache._online_bytes == budget_for_two

    with torch.no_grad():
        cache.prefill_online_plans(steps)
    assert open_count == 3
    _assert_matches_dense(cache, arch, refs, steps["s0"], "s0", expect_warm=True)
    _assert_matches_dense(cache, arch, refs, steps["s1"], "s1", expect_warm=True)
    assert open_count == 3
    assert cache._online_transient is None

    _assert_matches_dense(cache, arch, refs, steps["s2"], "s2", expect_warm=False)
    assert cache._online_transient is not None and cache._online_transient[0][0] == "s2"
    cache.clear()
    assert cache._online_bytes == 0 and cache._online_transient is None and not cache._online_plans


def test_online_adaln_tp2_budget_overflow_keeps_ranks_lockstep(tmp_path, monkeypatch):
    """Verify TP2 ranks execute identical collectives and warm hits under bounded budgets."""
    import vllm.distributed as vllm_dist
    import vllm.distributed.parallel_state as vllm_ps

    class _CpuGroupHolder:
        def __init__(self) -> None:
            self.cpu_group = object()

    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=43)
    save_file(weights, str(tmp_path / "model.safetensors"))

    one_plan_bytes = (arch.num_layers * arch.adaln_out_features + arch.final_adaln_out_features) * 2
    num_projs = arch.num_layers + 1
    monkeypatch.setattr(vllm_ps, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm_ps, "get_tp_group", lambda: _CpuGroupHolder())
    monkeypatch.setattr(dist_utils.dist, "all_reduce", lambda status, op, group: None)

    steps = {f"step_{i}": torch.randn(1, arch.time_embed_dim, dtype=torch.float32) for i in range(3)}

    for budget, expected_calls in ((one_plan_bytes, 5 * num_projs), (one_plan_bytes // 2, 6 * num_projs)):
        caches = [
            MiniMaxH3RuntimeAdalnCache(max_bytes=budget, online_checkpoint=True),
            MiniMaxH3RuntimeAdalnCache(max_bytes=budget, online_checkpoint=True),
        ]
        for c in caches:
            c.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)

        rank_calls = [0, 0]
        tls = threading.local()
        barrier = threading.Barrier(2)
        gather_slots: list[torch.Tensor | None] = [None, None]
        worker_errors: list[BaseException] = []

        def get_rank() -> int:
            return int(tls.rank)

        def lockstep_gather(t: torch.Tensor) -> torch.Tensor:
            r = int(tls.rank)
            rank_calls[r] += 1
            gather_slots[r] = t
            barrier.wait(timeout=10.0)
            s0, s1 = gather_slots[0], gather_slots[1]
            assert s0 is not None and s1 is not None
            out = torch.cat((s0, s1), dim=-1)
            barrier.wait(timeout=10.0)
            return out

        monkeypatch.setattr(vllm_dist, "get_tensor_model_parallel_rank", get_rank)
        monkeypatch.setattr(vllm_dist, "tensor_model_parallel_all_gather", lockstep_gather)

        def run_rank(r: int) -> None:
            tls.rank = r
            try:
                with torch.no_grad():
                    for _cycle in range(2):
                        caches[r].prefill_online_plans(steps)
                        for digest, emb in steps.items():
                            caches[r].prepare(emb, digest=digest)
                            silu_bf16 = F.silu(emb).to(torch.bfloat16)
                            for layer_idx in range(arch.num_layers):
                                prefix = f"blocks.{layer_idx}.adaln_proj"
                                got = caches[r].lookup_online(f"{prefix}.linear", emb)
                                w, b, _, _ = refs[prefix]
                                assert torch.equal(got, F.linear(silu_bf16, w, b))
                            got_final = caches[r].lookup_online("final_layer.adaln_proj.linear", emb)
                            wf, bf, _, _ = refs["final_layer.adaln_proj"]
                            assert torch.equal(got_final, F.linear(silu_bf16, wf, bf))
                        caches[r].release_online_transient()
                        assert caches[r]._online_transient is None
                        assert caches[r]._online_bytes <= budget
            except BaseException as exc:
                worker_errors.append(exc)
                barrier.abort()

        threads = [threading.Thread(target=run_rank, args=(0,)), threading.Thread(target=run_rank, args=(1,))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if worker_errors:
            raise worker_errors[0]

        assert rank_calls[0] == rank_calls[1] == expected_calls
        assert set(caches[0]._online_plans.keys()) == set(caches[1]._online_plans.keys())


def test_image_pipeline_denoise_releases_online_transient_on_exit(tmp_path):
    """Verify MiniMaxH3ImagePipeline._denoise clears transient plans on normal and failing exits."""
    from contextlib import nullcontext

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3AdalnStep

    arch = _small_arch()
    weights, _ = _make_adaln_weights(arch, seed=53)
    save_file(weights, str(tmp_path / "model.safetensors"))
    one_plan_bytes = (arch.num_layers * arch.adaln_out_features + arch.final_adaln_out_features) * 2

    class _NoopProgressBar:
        def update(self, *_args: object, **_kwargs: object) -> None:
            return None

    class _StubOnlineDiT:
        def __init__(self, *, fail_mode: str | None = None) -> None:
            self.adaln_cache = MiniMaxH3RuntimeAdalnCache(max_bytes=one_plan_bytes // 2, online_checkpoint=True)
            self.adaln_cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)
            self.fail_mode = fail_mode

        def prepare_rope_table(self, *_args: object, **_kwargs: object) -> None:
            return None

        def prefill_adaln_projections(self, timestep_groups):
            groups = list(timestep_groups)
            steps = tuple(
                MiniMaxH3AdalnStep(
                    embedding=torch.full((1, arch.time_embed_dim), float(i + 1)),
                    digest=f"step_{i}",
                )
                for i, _ in enumerate(groups)
            )
            self.adaln_cache.prefill_online_plans({s.digest: s.embedding for s in steps})
            if self.fail_mode == "after_prefill":
                raise RuntimeError("post-prefill error")
            return steps

        def __call__(self, *, pdd_step: int, adaln_step=None, **_kwargs: object):
            assert adaln_step is not None
            self.adaln_cache.prepare(adaln_step.embedding, key=adaln_step.digest)
            _ = self.adaln_cache.lookup_online("blocks.0.adaln_proj.linear", adaln_step.embedding)
            assert self.adaln_cache._online_transient is not None
            if self.fail_mode == "mid_step" and pdd_step == 1:
                raise RuntimeError("mid-denoise error")
            if self.fail_mode == "aborted" and pdd_step == 1:
                raise DiffusionRequestAbortedError("request aborted")
            return torch.zeros((4, 96)), None

    for fail_mode, exc_cls, exc_match in (
        (None, None, None),
        ("after_prefill", RuntimeError, "post-prefill error"),
        ("mid_step", RuntimeError, "mid-denoise error"),
        ("aborted", DiffusionRequestAbortedError, "request aborted"),
    ):
        dit = _StubOnlineDiT(fail_mode=fail_mode)
        pipe = h3i.MiniMaxH3ImagePipeline.__new__(h3i.MiniMaxH3ImagePipeline)
        torch.nn.Module.__init__(pipe)
        pipe.device = torch.device("cpu")
        pipe.transformer = dit
        pipe.pdd_sigmas = (1.0, 0.7, 0.3, 0.0)
        pipe._prefill_adaln = False
        pipe._online_adaln = True
        pipe._reuse_refined_text = False
        pipe.od_config = OmniDiffusionConfig(model="dummy")
        pipe.progress_bar = lambda total: nullcontext(_NoopProgressBar())

        with set_forward_context(vllm_config=None, omni_diffusion_config=pipe.od_config), torch.no_grad():
            if exc_cls is None:
                out = pipe._denoise(
                    hidden=torch.zeros((2, 64)),
                    text_tags=torch.zeros((2,), dtype=torch.long),
                    grids=[],
                    anchors=torch.zeros((0, 96)),
                    target_noise=torch.zeros((4, 96)),
                    latent_h=4,
                    latent_w=4,
                    num_steps=3,
                )
                assert out.shape == (4, 96)
            else:
                assert exc_match is not None
                with pytest.raises(exc_cls, match=exc_match):
                    pipe._denoise(
                        hidden=torch.zeros((2, 64)),
                        text_tags=torch.zeros((2,), dtype=torch.long),
                        grids=[],
                        anchors=torch.zeros((0, 96)),
                        target_noise=torch.zeros((4, 96)),
                        latent_h=4,
                        latent_w=4,
                        num_steps=3,
                    )
        assert dit.adaln_cache._online_transient is None
        assert dit.adaln_cache._online_bytes == 0


def test_online_adaln_lru_evicts_stale_schedules_and_preserves_touched_entries(tmp_path, monkeypatch):
    """Verify OrderedDict LRU pre-evicts stale schedules within max_bytes peak live payload."""
    arch = _small_arch()
    weights, refs = _make_adaln_weights(arch, seed=59)
    save_file(weights, str(tmp_path / "model.safetensors"))

    one_plan_bytes = (arch.num_layers * arch.adaln_out_features + arch.final_adaln_out_features) * 2
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=2 * one_plan_bytes, online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)

    tracked_tensors: list[tuple[weakref.ReferenceType[torch.Tensor], int]] = []
    prefill_depth = 0
    peak_live_bytes = 0
    real_prefill = cache.prefill_online_plans
    real_linear = torch.nn.functional.linear

    def live_payload_bytes() -> int:
        gc.collect()
        return sum(nbytes for ref, nbytes in tracked_tensors if ref() is not None)

    def tracked_prefill(embeddings: Mapping[str, torch.Tensor]) -> None:
        nonlocal prefill_depth
        prefill_depth += 1
        try:
            real_prefill(embeddings)
        finally:
            prefill_depth -= 1

    def tracking_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        nonlocal peak_live_bytes
        out = real_linear(x, w, b)
        if prefill_depth > 0:
            tracked_tensors.append((weakref.ref(out), out.numel() * out.element_size()))
            peak_live_bytes = max(peak_live_bytes, live_payload_bytes())
        return out

    monkeypatch.setattr(cache, "prefill_online_plans", tracked_prefill)
    monkeypatch.setattr(torch.nn.functional, "linear", tracking_linear)

    sched_a = {f"a{i}": torch.randn(1, arch.time_embed_dim, dtype=torch.float32) for i in range(2)}
    sched_b = {f"b{i}": torch.randn(1, arch.time_embed_dim, dtype=torch.float32) for i in range(2)}
    extra = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)
    overflow = torch.randn(1, arch.time_embed_dim, dtype=torch.float32)

    with torch.no_grad():
        cache.prefill_online_plans(sched_a)
        assert peak_live_bytes == 2 * one_plan_bytes
        _assert_matches_dense(cache, arch, refs, sched_a["a1"], "a1", expect_warm=True)
        _assert_matches_dense(cache, arch, refs, sched_a["a0"], "a0", expect_warm=True)
        cache.release_online_transient()

        peak_live_bytes = 0
        _assert_matches_dense(cache, arch, refs, extra, "extra", expect_warm=False)
        assert peak_live_bytes == 2 * one_plan_bytes
        assert live_payload_bytes() == 2 * one_plan_bytes
        assert [k[0] for k in cache._online_plans] == ["a0", "extra"]
        assert cache._online_bytes == 2 * one_plan_bytes
        _assert_matches_dense(cache, arch, refs, sched_a["a0"], "a0", expect_warm=True)
        _assert_matches_dense(cache, arch, refs, extra, "extra", expect_warm=True)

        cache.prefill_online_plans({"a0": sched_a["a0"], "extra": extra, "overflow": overflow})
        _assert_matches_dense(cache, arch, refs, overflow, "overflow", expect_warm=False)
        assert cache._online_transient is not None
        assert live_payload_bytes() == 3 * one_plan_bytes

        peak_live_bytes = 0
        cache.prefill_online_plans(sched_b)
        assert cache._online_transient is None
        assert peak_live_bytes == 2 * one_plan_bytes
        assert live_payload_bytes() == 2 * one_plan_bytes
        assert [k[0] for k in cache._online_plans] == ["b0", "b1"]
        assert cache._online_bytes == 2 * one_plan_bytes
        _assert_matches_dense(cache, arch, refs, sched_b["b0"], "b0", expect_warm=True)
        _assert_matches_dense(cache, arch, refs, sched_b["b1"], "b1", expect_warm=True)

        rebind_dir = tmp_path / "rebound"
        rebind_dir.mkdir()
        weights_2, refs_2 = _make_adaln_weights(arch, seed=67)
        save_file(weights_2, str(rebind_dir / "model.safetensors"))
        cache.bind_online_checkpoint(rebind_dir, num_layers=arch.num_layers)
        assert not cache._online_plans and cache._online_bytes == 0
        assert live_payload_bytes() == 0
        _assert_matches_dense(cache, arch, refs_2, sched_b["b0"], "b0", expect_warm=False)


def test_online_adaln_fp32_autocast_prefilter_uses_output_dtype_itemsize(tmp_path, monkeypatch):
    """Verify non-BF16 autocast pre-filtering sizes plans with the active output dtype itemsize."""
    arch = _small_arch()
    weights, _ = _make_adaln_weights(arch, seed=61)
    save_file(weights, str(tmp_path / "model.safetensors"))

    bf16_plan_bytes = (arch.num_layers * arch.adaln_out_features + arch.final_adaln_out_features) * 2
    fp32_plan_bytes = bf16_plan_bytes * 2
    cache = MiniMaxH3RuntimeAdalnCache(max_bytes=fp32_plan_bytes, online_checkpoint=True)
    cache.bind_online_checkpoint(tmp_path, num_layers=arch.num_layers)

    linear_calls = 0
    real_linear = torch.nn.functional.linear

    def counting_linear(x, w, b=None):
        nonlocal linear_calls
        linear_calls += 1
        return real_linear(x.float(), w.float(), None if b is None else b.float())

    monkeypatch.setattr(torch, "is_autocast_enabled", lambda _device_type="cpu": True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda _device_type="cpu": torch.float32)
    monkeypatch.setattr(torch.nn.functional, "linear", counting_linear)
    steps = {f"fp32_{i}": torch.randn(1, arch.time_embed_dim, dtype=torch.float32) for i in range(2)}

    with torch.no_grad():
        cache.prefill_online_plans(steps)

    assert linear_calls == arch.num_layers + 1
    assert [k[0] for k in cache._online_plans] == ["fp32_0"]
    assert cache._online_bytes == fp32_plan_bytes
    assert cache._online_transient is None
