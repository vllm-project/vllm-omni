# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_omni.diffusion.worker.diffusion_worker as diffusion_worker_module
from tests.helpers.kv_groups import full_attention_group
from tests.helpers.kv_layout import build_kv_cache_tensor, layout_for_backend
from vllm_omni.diffusion.attention.layer import Attention, DiffusionFullAttentionSpec
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _Backend:
    @classmethod
    def indexes_kv_by_block_stride(cls) -> bool:
        return True


class _RunnerKVBackend:
    def __init__(self) -> None:
        self.kv_cache_config = None

    def register_kv_cache_layers(self, layers):
        return {layer_name: spec for layer_name, (_layer, spec) in layers.items()}

    def initialize_kv_cache(self, config) -> None:
        configured_layers = {layer_name for group in config.kv_cache_groups for layer_name in group.layer_names}
        if configured_layers != {"image_attention"}:
            raise ValueError(
                "Rank-local Diffusion KVCacheConfig layer mismatch: "
                f"expected=['image_attention'], configured={sorted(configured_layers)}"
            )
        self.kv_cache_config = config


def _attention(*, enabled: bool, prefix: str = "image_attention") -> Attention:
    attention = Attention.__new__(Attention)
    nn.Module.__init__(attention)
    attention.prefix = prefix
    attention.paged_kv_cache_role = "primary" if enabled else None
    attention.paged_kv_cache_dtype = torch.bfloat16
    attention.num_kv_heads = 2
    attention.head_size = 8
    attention.causal = False
    attention.attn_backend = _Backend
    attention._schedule_candidate_checks = []
    return attention


def _runner(attention: Attention) -> DiffusionModelRunner:
    runner = object.__new__(DiffusionModelRunner)
    runner.od_config = SimpleNamespace(diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER, kv_transfer_config=None)
    runner.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=4),
        model_config=SimpleNamespace(dtype=torch.float16),
    )
    pipeline = nn.Module()
    pipeline.image_attention = attention
    runner.pipeline = pipeline
    runner.diffusion_kv_backend = _RunnerKVBackend()
    return runner


def test_runner_discovers_native_spec_from_loaded_attention() -> None:
    specs = _runner(_attention(enabled=True)).get_kv_cache_spec()

    assert set(specs) == {"image_attention"}
    spec = specs["image_attention"]
    # Upstream #61452 retired DiffusionFullAttentionSpec; an opted-in diffusion layer
    # resolves the omni-local full-attention geometry instead.
    assert isinstance(spec, DiffusionFullAttentionSpec)
    assert spec.block_size == 4
    assert spec.num_kv_heads == 2
    assert spec.head_size == 8
    assert spec.dtype is torch.bfloat16
    # vLLM 0.29 moved the block-stride decision off the spec onto the resolved
    # physical layout; the backend's declaration must still select one.
    assert layout_for_backend(_Backend).is_block_outermost is True
    assert spec.non_causal is True


def test_runner_uses_attention_prefix_as_canonical_layer_name() -> None:
    runner = _runner(_attention(enabled=True, prefix="layers.0.self_attn.image_attn.attn"))

    specs = runner.get_kv_cache_spec()

    assert set(specs) == {"layers.0.self_attn.image_attn.attn"}


def test_runner_rejects_duplicate_attention_prefixes() -> None:
    runner = _runner(_attention(enabled=True, prefix="shared"))
    second_attention = _attention(enabled=True, prefix="shared")
    runner.pipeline.second_image_attention = second_attention

    with pytest.raises(RuntimeError, match="Duplicate canonical paged Diffusion Attention prefix 'shared'"):
        runner.get_kv_cache_spec()


def test_runner_rejects_paged_mode_without_cache_enabled_attention() -> None:
    runner = _runner(_attention(enabled=False))

    with pytest.raises(RuntimeError, match="no cache-enabled Attention"):
        runner.get_kv_cache_spec()


def test_runner_retains_matching_rank_local_config() -> None:
    runner = _runner(_attention(enabled=True))
    spec = runner.get_kv_cache_spec()["image_attention"]
    config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[build_kv_cache_tensor(spec, 8, ["image_attention"])],
        kv_cache_groups=[full_attention_group(["image_attention"], spec)],
    )

    runner.set_kv_cache_config(config)

    assert runner.kv_cache_config is config


def test_runner_rejects_rank_local_config_for_different_layers() -> None:
    runner = _runner(_attention(enabled=True))
    spec = runner.get_kv_cache_spec()["image_attention"]
    config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[build_kv_cache_tensor(spec, 8, ["other_attention"])],
        kv_cache_groups=[full_attention_group(["other_attention"], spec)],
    )

    with pytest.raises(ValueError, match="layer mismatch"):
        runner.set_kv_cache_config(config)


@pytest.mark.parametrize("worker_layout", [None, "LBNHC"])
def test_worker_selects_its_rank_local_config(mocker, worker_layout) -> None:
    worker = object.__new__(DiffusionWorker)
    worker.rank = 1
    worker.od_config = mocker.Mock(num_gpus=2)
    worker.vllm_config = mocker.Mock(
        spec=VllmConfig,
        model_config=mocker.Mock(max_model_len=None),
        cache_config=CacheConfig(),
        parallel_config=mocker.Mock(prefill_context_parallel_size=1),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeConnector", kv_role="kv_consumer", engine_id="dit-engine-1"
        ),
    )
    worker.vllm_config.cache_config.kv_cache_layout = worker_layout
    worker._maybe_get_memory_pool_context = lambda _tag: nullcontext()
    worker.model_runner = mocker.Mock(spec=DiffusionModelRunner)
    configs = [KVCacheConfig(num_blocks=n, kv_cache_tensors=[], kv_cache_groups=[]) for n in (4, 8)]
    for config in configs:
        config.kv_cache_layout = "LBHNC"

    def initialize(vllm_config, kv_cache_config):
        # vLLM 0.34 Mooncake reads this before the runner allocates KV pages.
        assert vllm_config.cache_config.get_resolved_kv_cache_layout() is KVCacheLayout.LBHNC

    ensure_initialized = mocker.patch(
        "vllm_omni.diffusion.diffusion_kv.kv_connector.ensure_kv_transfer_initialized", side_effect=initialize
    )

    if worker_layout is not None:
        with pytest.raises(ValueError, match="disagrees with the layout resolved by the control plane"):
            worker.set_kv_cache_configs(configs, 64)
        ensure_initialized.assert_not_called()
        worker.model_runner.set_kv_cache_config.assert_not_called()
        return

    worker.set_kv_cache_configs(configs, 64)

    worker.model_runner.set_kv_cache_config.assert_called_once_with(configs[1])
    ensure_initialized.assert_called_once_with(worker.vllm_config, configs[1])
    assert worker.vllm_config.model_config.max_model_len == 64
    assert worker.vllm_config.cache_config.num_gpu_blocks == 8
    with pytest.raises(ValueError, match="rank count mismatch"):
        worker.set_kv_cache_configs(configs[:1], 64)


def test_worker_honors_explicit_kv_memory_budget(monkeypatch) -> None:
    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_memory_bytes=4096))
    worker.init_snapshot = SimpleNamespace(free_memory=16384)
    worker.requested_memory = 8192
    worker.model_runner = SimpleNamespace(profile_run=Mock(), model_memory_usage=1024)
    monkeypatch.setattr(diffusion_worker_module, "_all_gather_rank_values", lambda value: [value])
    profile_request = object()

    assert worker.determine_available_kv_memory(profile_request) == [4096]
    worker.model_runner.profile_run.assert_not_called()


def test_worker_treats_zero_kv_memory_budget_as_profiled_auto_sizing(monkeypatch) -> None:
    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", SimpleNamespace(empty_cache=Mock()))
    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.init_snapshot = SimpleNamespace(free_memory=900)
    worker.requested_memory = 750
    worker.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=0,
            gpu_memory_utilization=0.75,
        )
    )
    events = []
    monkeypatch.setattr(diffusion_worker_module, "freeze_gc_heap", lambda: events.append("freeze"))
    monkeypatch.setattr(diffusion_worker_module.gc, "unfreeze", lambda: events.append("unfreeze"))
    profile_run = Mock(side_effect=lambda _: events.append("profile"))
    worker.model_runner = SimpleNamespace(profile_run=profile_run, model_memory_usage=100)
    monkeypatch.setattr(diffusion_worker_module, "_all_gather_rank_values", lambda value: [value])
    profile_result = SimpleNamespace(
        non_kv_cache_memory=400,
        after_profile=SimpleNamespace(free_memory=500),
    )
    monkeypatch.setattr(
        diffusion_worker_module,
        "memory_profiling",
        lambda snapshot, weights_memory: nullcontext(profile_result),
    )
    profile_request = object()

    assert worker.determine_available_kv_memory(profile_request) == [350]
    worker.model_runner.profile_run.assert_called_once_with(profile_request)
    assert events == ["freeze", "profile", "unfreeze"]


@pytest.mark.parametrize("non_kv_cache_memory", [750, 800])
def test_worker_rejects_non_positive_profiled_kv_memory(monkeypatch, non_kv_cache_memory: int) -> None:
    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", SimpleNamespace(empty_cache=Mock()))
    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.init_snapshot = SimpleNamespace(free_memory=900)
    worker.requested_memory = 750
    worker.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None,
            gpu_memory_utilization=0.75,
        )
    )
    worker.model_runner = SimpleNamespace(profile_run=Mock(), model_memory_usage=100)
    monkeypatch.setattr(diffusion_worker_module, "_all_gather_rank_values", lambda value: [value])
    profile_result = SimpleNamespace(
        non_kv_cache_memory=non_kv_cache_memory,
        after_profile=SimpleNamespace(free_memory=100),
    )
    monkeypatch.setattr(
        diffusion_worker_module,
        "memory_profiling",
        lambda snapshot, weights_memory: nullcontext(profile_result),
    )
    profile_request = object()

    with pytest.raises(
        RuntimeError,
        match=(
            "rank 0: RuntimeError: No memory remains for Diffusion KV cache after profiling: "
            f"requested_memory=750 bytes, non_kv_cache_memory={non_kv_cache_memory} bytes"
        ),
    ):
        worker.determine_available_kv_memory(profile_request)

    worker.model_runner.profile_run.assert_called_once_with(profile_request)


def test_worker_profiles_activation_headroom_instead_of_current_residency(monkeypatch) -> None:
    monkeypatch.setattr(diffusion_worker_module, "current_omni_platform", SimpleNamespace(empty_cache=Mock()))
    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.init_snapshot = SimpleNamespace(free_memory=1200)
    worker.requested_memory = 1000
    worker.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None,
            gpu_memory_utilization=0.8,
        )
    )
    worker.model_runner = SimpleNamespace(profile_run=Mock(), model_memory_usage=250)
    monkeypatch.setattr(diffusion_worker_module, "_all_gather_rank_values", lambda value: [value])
    profile_result = SimpleNamespace(
        non_kv_cache_memory=650,
        after_profile=SimpleNamespace(free_memory=550),
    )
    profiling_calls = []

    def profile(snapshot, *, weights_memory):
        profiling_calls.append((snapshot, weights_memory))
        return nullcontext(profile_result)

    monkeypatch.setattr(
        diffusion_worker_module,
        "memory_profiling",
        profile,
    )
    profile_request = object()

    assert worker.determine_available_kv_memory(profile_request) == [350]
    assert profiling_calls == [(worker.init_snapshot, 250)]
    worker.model_runner.profile_run.assert_called_once_with(profile_request)


def test_worker_rejects_profile_without_preload_snapshot(monkeypatch) -> None:
    worker = object.__new__(DiffusionWorker)
    worker.init_snapshot = None
    worker.requested_memory = None
    worker.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(kv_cache_memory_bytes=None))
    worker.model_runner = SimpleNamespace()
    monkeypatch.setattr(diffusion_worker_module, "_all_gather_rank_values", lambda value: [value])

    with pytest.raises(RuntimeError, match="snapshot was not captured before model loading"):
        worker.determine_available_kv_memory(object())


def test_rank_probe_gathers_local_failure_before_raising(monkeypatch) -> None:
    gathered = []

    def gather(local_result):
        gathered.append(local_result)
        return [local_result, (True, "peer-result")]

    def fail_local_probe():
        raise ValueError("local failure")

    monkeypatch.setattr(diffusion_worker_module, "_all_gather_rank_values", gather)

    with pytest.raises(RuntimeError, match="rank 0: ValueError: local failure"):
        diffusion_worker_module._run_and_gather_rank_values(
            "test probe",
            fail_local_probe,
        )

    assert gathered == [(False, "ValueError: local failure")]


def test_hunyuan_native_layer_identity_matches_ar_spec(monkeypatch):
    import vllm_omni.diffusion.models.hunyuan_image3.hunyuan_image3_transformer as hy3

    monkeypatch.setattr(hy3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(hy3, "get_sequence_parallel_world_size", lambda: 1)
    monkeypatch.setattr(hy3, "get_allgather_parallel_world_size", lambda: 1)
    monkeypatch.setattr(hy3, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(hy3, "QKVParallelLinear", lambda **_: nn.Identity())
    monkeypatch.setattr(hy3, "RowParallelLinear", lambda **_: nn.Identity())
    monkeypatch.setattr(hy3, "get_rope", lambda **_: nn.Identity())

    # Only backend construction is fake; execute both HY3 constructors and the
    # real runner spec-discovery path, including the actual Attention prefix.
    def attention(**kwargs):
        return _attention(enabled=kwargs.get("paged_kv_cache_role") is not None, prefix=kwargs["prefix"])

    monkeypatch.setattr(hy3, "Attention", attention)
    model = hy3.HunYuanAttention(
        config=SimpleNamespace(num_key_value_heads=2, attention_head_dim=8),
        hidden_size=16,
        num_heads=2,
        num_kv_heads=2,
        prefix="layers.3.self_attn",
    )
    runner = _runner(model.image_attn.attn)
    assert set(runner.get_kv_cache_spec()) == {"model.layers.3.self_attn.attn"}
