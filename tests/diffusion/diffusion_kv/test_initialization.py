# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_omni.diffusion.diffusion_kv.initialization as initialization
import vllm_omni.diffusion.vllm_config as diffusion_vllm_config
from vllm_omni.diffusion.attention.layer import DiffusionFullAttentionSpec
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.diffusion_kv.policy import DiffusionKVPolicy, MoTKVPolicy
from vllm_omni.diffusion.diffusion_kv.streaming import StreamingKVConfig
from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler
from vllm_omni.experimental.ar_diffusion.kv_cache.scheduling import ARKVSchedule
from vllm_omni.quantization import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _Executor:
    def __init__(self) -> None:
        self.specs = [{"layer0": object()}, {"layer0": object()}]
        self.memory = [1024, 1024]
        self.configs = None
        self.resolved_max_model_len = None
        self.profile_requests = None

    def get_kv_cache_specs(self):
        return self.specs

    def determine_available_kv_memory(self, profile_requests):
        self.profile_requests = profile_requests
        return self.memory

    def set_kv_cache_configs(self, configs, resolved_max_model_len) -> None:
        self.configs = configs
        self.resolved_max_model_len = resolved_max_model_len


def _od_config(**overrides):
    values = dict(
        model="test-diffusion",
        stage_role=None,
        model_stage=None,
        model_class_name=None,
        omni_kv_config={},
        diffusion_attention_schedule=None,
        diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER,
        dtype=torch.bfloat16,
        max_model_len=64,
        quantization_config=None,
        tf_model_config=None,
        enforce_eager=True,
        is_moe=False,
        moe_backend="auto",
        linear_backend="auto",
        additional_config={},
        profiler_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        gpu_memory_utilization=0.9,
        kv_cache_memory_bytes=None,
        max_num_seqs=1,
        diffusion_kv_max_rows_per_request=1,
        max_num_batched_tokens=64,
        lora_application="runtime",
        num_gpus=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_control_plane_builds_worker_and_scheduler_configs(monkeypatch) -> None:
    executor = _Executor()
    od_config = _od_config(num_gpus=2, max_model_len=-1)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=256),
        max_in_flight_tokens=128,
    )
    worker_configs = [object(), object()]
    scheduler_kv_cache_config = object()
    profile_requests = [object()]
    monkeypatch.setattr(initialization, "create_diffusion_vllm_config", lambda *args, **kwargs: vllm_config)
    build = Mock(return_value=(worker_configs, scheduler_kv_cache_config))
    monkeypatch.setattr(
        initialization,
        "build_native_kv_cache_configs",
        build,
    )
    monkeypatch.setattr(initialization, "resolve_kv_cache_block_sizes", lambda *args: (16, 16))

    result = initialization.initialize_diffusion_kv_control_plane(
        executor,
        od_config,
        profile_requests=profile_requests,
        device=torch.device("cpu"),
    )

    build.assert_called_once_with(vllm_config, executor.specs, executor.memory)
    assert result == (scheduler_kv_cache_config, 16, 16, vllm_config)
    assert executor.configs == worker_configs
    assert executor.resolved_max_model_len == vllm_config.model_config.max_model_len
    assert executor.profile_requests is profile_requests


def test_dense_mode_skips_worker_kv_initialization(monkeypatch) -> None:
    executor = _Executor()
    od_config = _od_config(diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY)
    get_device = Mock(side_effect=AssertionError("dense mode must not resolve a KV device"))
    monkeypatch.setattr(initialization.current_omni_platform, "get_torch_device", get_device)

    result = initialization.initialize_diffusion_kv_control_plane(executor, od_config)

    assert result is None
    assert executor.configs is None
    get_device.assert_not_called()


def test_control_plane_rejects_rank_count_mismatch(monkeypatch) -> None:
    executor = _Executor()
    executor.memory = [1024]
    od_config = _od_config(num_gpus=2)
    monkeypatch.setattr(initialization, "create_diffusion_vllm_config", lambda *args, **kwargs: object())

    with pytest.raises(ValueError, match="rank count mismatch"):
        initialization.initialize_diffusion_kv_control_plane(
            executor,
            od_config,
            profile_requests=[object()],
            device=torch.device("cpu"),
        )


def test_paged_control_plane_requires_prepared_profile_request() -> None:
    with pytest.raises(ValueError, match="prepared memory profile requests"):
        initialization.initialize_diffusion_kv_control_plane(
            _Executor(),
            _od_config(),
            device=torch.device("cpu"),
        )


def test_native_config_builder_produces_matching_worker_and_scheduler_pools() -> None:
    od_config = _od_config()
    vllm_config = diffusion_vllm_config.create_diffusion_vllm_config(torch.device("cpu"), od_config)
    spec = DiffusionFullAttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        non_causal=True,
    )
    num_blocks = 32

    worker_configs, scheduler_kv_cache_config = initialization.build_native_kv_cache_configs(
        vllm_config,
        [{"layer0": spec}],
        [spec.page_size_bytes * num_blocks],
    )

    assert len(worker_configs) == 1
    assert worker_configs[0].num_blocks == num_blocks
    assert scheduler_kv_cache_config.num_blocks == num_blocks
    assert worker_configs[0].kv_cache_groups == scheduler_kv_cache_config.kv_cache_groups


def test_native_control_plane_config_initializes_scheduler() -> None:
    od_config = _od_config()
    vllm_config = diffusion_vllm_config.create_diffusion_vllm_config(torch.device("cpu"), od_config)
    spec = DiffusionFullAttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        non_causal=True,
    )
    _, scheduler_kv_cache_config = initialization.build_native_kv_cache_configs(
        vllm_config,
        [{"layer0": spec}],
        [spec.page_size_bytes * 32],
    )

    scheduler = RequestScheduler()
    policy = ARKVSchedule(regular_blocks=1, first_blocks=1, rollout=False, step_execution=False)
    streaming = StreamingKVConfig(scheduler_kv_cache_config, policy)
    scheduler.initialize_streaming_kv([streaming])
    assert isinstance(scheduler.kv_cache_manager.policy, DiffusionKVPolicy)
    assert scheduler.kv_cache_manager.policy is policy
    scheduler.initialize(
        od_config,
        kv_cache_config=scheduler_kv_cache_config,
        scheduler_block_size=spec.block_size,
        hash_block_size=spec.block_size,
        kv_vllm_config=vllm_config,
    )

    assert scheduler.kv_cache_manager is not None
    assert isinstance(scheduler.kv_cache_manager.policy, MoTKVPolicy)
    assert not scheduler.kv_cache_manager.is_streaming
    with pytest.raises(ValueError, match="cannot own the same stage"):
        scheduler.initialize_streaming_kv([streaming])
    scheduler.close()
    assert scheduler.kv_cache_manager is None


def test_dense_config_keeps_new_paged_sizing_inputs_inactive() -> None:
    od_config = _od_config(
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=4,
            data_parallel_size=1,
            enable_expert_parallel=False,
        ),
        gpu_memory_utilization=0.5,
        kv_cache_memory_bytes=4096,
        max_num_batched_tokens=64,
    )
    vllm_config = diffusion_vllm_config.create_base_diffusion_vllm_config(torch.device("cpu"), od_config)
    original_pp_size = vllm_config.parallel_config.pipeline_parallel_size
    original_memory_utilization = vllm_config.cache_config.gpu_memory_utilization
    original_memory_bytes = vllm_config.cache_config.kv_cache_memory_bytes
    original_token_budget = vllm_config.scheduler_config.max_num_batched_tokens

    diffusion_vllm_config.configure_diffusion_vllm_config(vllm_config, od_config)

    assert vllm_config.parallel_config.pipeline_parallel_size == original_pp_size
    assert vllm_config.cache_config.gpu_memory_utilization == original_memory_utilization
    assert vllm_config.cache_config.kv_cache_memory_bytes == original_memory_bytes
    assert vllm_config.scheduler_config.max_num_batched_tokens == original_token_budget


def test_hsdp_request_lanes_do_not_change_vllm_model_layout_dp() -> None:
    od_config = _od_config(
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=4,
            enable_expert_parallel=False,
            hsdp_data_parallel=True,
        ),
    )
    vllm_config = diffusion_vllm_config.create_base_diffusion_vllm_config(torch.device("cpu"), od_config)

    diffusion_vllm_config.configure_diffusion_vllm_config(vllm_config, od_config)

    assert vllm_config.parallel_config.data_parallel_size == 1


@pytest.fixture
def non_xpu_moe_platform(monkeypatch):
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: False)


@pytest.mark.parametrize(
    ("is_moe", "lora_backend", "lora_path", "enable_moe_lora", "expects_lora"),
    [
        (True, "peft", None, False, False),
        (True, "peft", None, True, True),
        (True, "peft", "/adapter", False, True),
        (True, "distill", None, True, False),
        (False, "peft", None, True, False),
    ],
)
@pytest.mark.usefixtures("non_xpu_moe_platform")
def test_diffusion_config_opts_in_moe_lora_before_model_load(
    is_moe,
    lora_backend,
    lora_path,
    enable_moe_lora,
    expects_lora,
) -> None:
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            is_moe=is_moe,
            lora_backend=lora_backend,
            lora_path=lora_path,
            enable_moe_lora=enable_moe_lora,
            max_cpu_loras=3,
        ),
    )

    assert (config.lora_config is not None) is expects_lora
    if expects_lora:
        assert config.lora_config.max_lora_rank == 512
        assert config.lora_config.max_loras == 1
        assert config.lora_config.max_cpu_loras == 3


def test_xpu_enable_moe_lora_without_startup_adapter_stays_off(monkeypatch, caplog) -> None:
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: True)
    with caplog.at_level(logging.INFO, logger="vllm_omni.diffusion.vllm_config"):
        config = diffusion_vllm_config.create_diffusion_vllm_config(
            torch.device("cpu"),
            _od_config(
                is_moe=True,
                lora_backend="peft",
                lora_path=None,
                enable_moe_lora=True,
            ),
        )

    assert config.lora_config is None
    assert "EMULATION" in caplog.text


def test_xpu_startup_adapter_still_installs_moe_lora(monkeypatch) -> None:
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: True)
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            is_moe=True,
            lora_backend="peft",
            lora_path="/adapter",
            enable_moe_lora=False,
        ),
    )

    assert config.lora_config is not None


@pytest.mark.parametrize(
    ("lora_path", "enable_moe_lora", "expects_lora"),
    [
        (None, False, False),
        (None, True, True),
        ("/adapter", False, True),
    ],
)
@pytest.mark.usefixtures("non_xpu_moe_platform")
def test_moe_lora_opt_in_covers_online_mxfp4_without_quant_exceptions(
    lora_path,
    enable_moe_lora,
    expects_lora,
) -> None:
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=lora_path,
            enable_moe_lora=enable_moe_lora,
            max_cpu_loras=3,
            quantization_config=build_quant_config({"method": "online", "moe": "mxfp4"}),
        ),
    )

    assert (config.lora_config is not None) is expects_lora


def test_base_moe_without_opt_in_leaves_lora_config_unset() -> None:
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=None,
            enable_moe_lora=False,
            moe_backend="marlin",
            quantization_config=build_quant_config({"method": "online", "moe": "mxfp4"}),
        ),
    )

    assert config.kernel_config.moe_backend == "marlin"
    assert config.lora_config is None


@pytest.mark.usefixtures("non_xpu_moe_platform")
def test_enable_moe_lora_opts_in_for_non_mxfp4_online_moe() -> None:
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=None,
            enable_moe_lora=True,
            quantization_config=build_quant_config({"method": "online", "moe": "fp8_per_tensor_dynamic"}),
        ),
    )

    assert config.lora_config is not None


def _modelopt_mixed_config(dense, experts):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig

    layers = {"model.layers.0.self_attn.qkv_proj": dense, "model.layers.0.mlp.experts.0.down_proj": experts}
    return ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "group_size": 16,
            "exclude_modules": [],
            "quantized_layers": {name: {"quant_algo": algo} for name, algo in layers.items() if algo},
        }
    )


def _modelopt_nvfp4_config(quant_method="NVFP4"):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    return ModelOptNvFp4Config(quant_method=quant_method, is_checkpoint_nvfp4_serialized=True)


@pytest.mark.parametrize(
    ("quant_config", "lora_path", "enable_moe_lora", "moe_backend", "expects_lora"),
    [
        (lambda: _modelopt_nvfp4_config(), None, False, "auto", False),
        (lambda: _modelopt_nvfp4_config(), None, False, "cutlass", False),
        (lambda: _modelopt_mixed_config("FP8", "NVFP4"), None, False, "auto", False),
        (lambda: _modelopt_mixed_config("NVFP4", "FP8"), None, False, "auto", False),
        (lambda: _modelopt_mixed_config("NVFP4", None), None, False, "auto", False),
        (lambda: _modelopt_nvfp4_config(), "/adapter", False, "auto", True),
        (lambda: _modelopt_nvfp4_config(), None, False, "marlin", False),
        (lambda: _modelopt_nvfp4_config("W4A16_NVFP4"), None, False, "auto", False),
        (lambda: _modelopt_mixed_config("FP8", "FP8"), None, False, "auto", False),
        (lambda: None, None, False, "auto", False),
        (lambda: _modelopt_nvfp4_config(), None, True, "auto", True),
        (lambda: _modelopt_nvfp4_config(), None, True, "marlin", True),
        (lambda: _modelopt_mixed_config("FP8", "NVFP4"), None, True, "auto", True),
        (lambda: _modelopt_mixed_config("NVFP4", "FP8"), None, True, "auto", True),
        (lambda: _modelopt_mixed_config("FP8", "FP8"), None, True, "auto", True),
    ],
)
@pytest.mark.usefixtures("non_xpu_moe_platform")
def test_modelopt_moe_lora_requires_explicit_opt_in(
    quant_config,
    lora_path,
    enable_moe_lora,
    moe_backend,
    expects_lora,
) -> None:
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=lora_path,
            enable_moe_lora=enable_moe_lora,
            moe_backend=moe_backend,
            quantization_config=quant_config(),
        ),
    )

    assert (config.lora_config is not None) is expects_lora


def test_enable_moe_lora_is_scoped_to_moe() -> None:
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=False,
            lora_backend="peft",
            lora_path=None,
            enable_moe_lora=True,
            quantization_config=build_quant_config({"method": "online", "moe": "mxfp4"}),
        ),
    )

    assert config.lora_config is None


@pytest.mark.parametrize(
    ("mode", "configured_capacity", "expected_capacity"),
    [
        (DiffusionKVCacheMode.DENSE_LEGACY, 32768, 32768),
        (
            DiffusionKVCacheMode.DENSE_LEGACY,
            None,
            diffusion_vllm_config.DEFAULT_DIFFUSION_MOE_LORA_MAX_TOKENS,
        ),
        (DiffusionKVCacheMode.PAGED_SCHEDULER, 32768, 32768),
    ],
)
@pytest.mark.usefixtures("non_xpu_moe_platform")
def test_moe_lora_token_capacity_uses_effective_diffusion_config(
    mode,
    configured_capacity,
    expected_capacity,
    monkeypatch,
) -> None:
    import vllm_omni.diffusion.worker.diffusion_worker as worker_module

    od_config = _od_config(
        diffusion_kv_mode=mode,
        is_moe=True,
        lora_backend=worker_module.LoRABackend.PEFT,
        lora_path=None,
        enable_moe_lora=True,
        lora_scale=1.0,
        max_cpu_loras=1,
        max_num_batched_tokens=configured_capacity,
    )
    vllm_config = diffusion_vllm_config.create_diffusion_vllm_config(torch.device("cpu"), od_config)
    manager_cls = Mock()
    monkeypatch.setattr(worker_module, "DiffusionLoRAManager", manager_cls)
    worker = object.__new__(worker_module.DiffusionWorker)
    worker.od_config = od_config
    worker.vllm_config = vllm_config
    worker.model_runner = Mock()
    worker.model_runner.pipeline.lora_is_fused = False
    worker.lora_manager = None
    worker.device = torch.device("cpu")

    worker.init_lora_manager()

    assert manager_cls.call_args.kwargs["max_num_batched_tokens"] == expected_capacity


@pytest.mark.parametrize(
    ("is_xpu", "opt_in", "guidance"),
    [
        pytest.param(False, False, "--enable-moe-lora", id="default"),
        pytest.param(True, True, r"startup `lora_path` .*required on XPU", id="xpu-opt-in-without-startup-adapter"),
    ],
)
def test_moe_lora_token_capacity_is_skipped_without_lora_config(monkeypatch, is_xpu, opt_in, guidance) -> None:
    import vllm.model_executor.layers.fused_moe as upstream_moe

    import vllm_omni.diffusion.worker.diffusion_worker as worker_module
    from vllm_omni.lora.request import LoRARequest

    class _Experts(torch.nn.Module):
        moe_config = SimpleNamespace(is_act_and_mul=True, num_experts=2)
        global_num_experts = 2

    monkeypatch.setattr(upstream_moe, "MoERunner", _Experts)
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: is_xpu)
    worker = object.__new__(worker_module.DiffusionWorker)
    worker.od_config = _od_config(
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        is_moe=True,
        lora_backend=worker_module.LoRABackend.PEFT,
        lora_path=None,
        enable_moe_lora=opt_in,
        lora_scale=1.0,
        max_cpu_loras=1,
    )
    worker.device = torch.device("cpu")
    worker.vllm_config = diffusion_vllm_config.create_diffusion_vllm_config(worker.device, worker.od_config)
    assert worker.vllm_config.lora_config is None
    pipeline = torch.nn.Module()
    pipeline.transformer = torch.nn.Module()
    pipeline.transformer.experts = _Experts()
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    worker.lora_manager = None
    worker.init_lora_manager()

    manager: worker_module.DiffusionLoRAManager | None = worker.lora_manager
    assert manager is not None
    assert manager._max_num_batched_tokens is None
    helper = SimpleNamespace(r=4, target_modules=["gate_proj"])
    monkeypatch.setattr(manager, "_load_adapter", lambda request: (SimpleNamespace(id=1), helper))
    with pytest.raises(RuntimeError, match=guidance):
        manager.set_active_adapter(LoRARequest(lora_name="expert", lora_int_id=1, lora_path="/expert"))
    assert manager._active_adapter_id is None
    assert not manager._registered_adapters


def test_paged_config_forwards_gpu_memory_utilization_to_native_cache_config() -> None:
    vllm_config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(gpu_memory_utilization=0.42),
    )

    assert vllm_config.cache_config.gpu_memory_utilization == 0.42


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
@pytest.mark.parametrize("requests,rows", [(1, 2), (2, 3)])
def test_native_config_counts_cfg_rows_once(enable_prefix_caching, requests, rows) -> None:
    od_config = _od_config(
        max_num_seqs=requests,
        diffusion_kv_max_rows_per_request=rows,
        enable_prefix_caching=enable_prefix_caching,
    )
    config = diffusion_vllm_config.create_diffusion_vllm_config(torch.device("cpu"), od_config)
    # Engine and Worker must see the same row capacity, including on reconfiguration.
    diffusion_vllm_config.configure_diffusion_vllm_config(config, od_config)
    assert config.scheduler_config.max_num_seqs == requests * rows
    assert od_config.max_num_seqs == requests
    assert config.cache_config.enable_prefix_caching is enable_prefix_caching


def test_diffusion_vllm_model_config_supplies_dtype_for_quant_methods() -> None:
    quantization_config = build_quant_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "FP8",
            "ignore": [],
        }
    )
    model_config = diffusion_vllm_config._make_diffusion_vllm_model_config(
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            quantization_config=quantization_config,
        )
    )

    assert model_config.dtype is torch.bfloat16
    assert model_config.quantization == "modelopt"
    assert model_config.quantization_config is quantization_config
    assert model_config.is_quantized
    assert model_config.is_moe is False
    assert model_config.is_nvfp4_quantized() is False
    assert model_config.original_max_model_len == model_config.max_model_len

    unquantized_model_config = diffusion_vllm_config._make_diffusion_vllm_model_config(
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            quantization_config=None,
        )
    )
    assert not unquantized_model_config.is_quantized


def test_minus_one_max_model_len_uses_model_limit() -> None:
    od_config = SimpleNamespace(
        max_model_len=-1,
        tf_model_config=SimpleNamespace(max_position_embeddings=4096),
        diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER,
    )

    assert diffusion_vllm_config.resolve_diffusion_max_model_len(od_config) == 4096

    model_config = diffusion_vllm_config._make_diffusion_vllm_model_config(
        _od_config(
            max_model_len=-1,
            tf_model_config=SimpleNamespace(max_position_embeddings=4096),
        )
    )
    assert model_config.max_model_len == 4096
    assert model_config.original_max_model_len == -1


def test_minus_one_max_model_len_is_auto_fitted_by_native_cache_sizing() -> None:
    vllm_config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            max_model_len=-1,
            tf_model_config=SimpleNamespace(max_position_embeddings=4096),
        ),
    )
    spec = DiffusionFullAttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        non_causal=True,
    )
    model_limit = vllm_config.model_config.max_model_len

    initialization.build_native_kv_cache_configs(
        vllm_config,
        [{"layer0": spec}],
        [spec.page_size_bytes * 16],
    )

    assert vllm_config.model_config.original_max_model_len == -1
    # Sixteen physical pages provide ``(16 - 1) * block_size`` tokens: vLLM 0.29
    # subtracts the null block that BlockPool permanently holds back before
    # sizing (check_enough_kv_cache_memory), so only 15 pages are usable.  The
    # native backend chooses the block geometry, so keep this assertion backend
    # independent instead of assuming the generic 16-token block size.
    expected_max_model_len = min(model_limit, spec.block_size * (16 - 1))
    assert vllm_config.model_config.max_model_len == expected_max_model_len
