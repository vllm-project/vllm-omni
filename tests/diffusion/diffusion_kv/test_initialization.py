# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.platforms.interface import DeviceCapability
from vllm.v1.kv_cache_interface import FullAttentionSpec

import vllm_omni.diffusion.diffusion_kv.initialization as initialization
import vllm_omni.diffusion.vllm_config as diffusion_vllm_config
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler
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
    spec = FullAttentionSpec(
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
    spec = FullAttentionSpec(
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
    scheduler.initialize(
        od_config,
        kv_cache_config=scheduler_kv_cache_config,
        scheduler_block_size=spec.block_size,
        hash_block_size=spec.block_size,
        kv_vllm_config=vllm_config,
    )

    assert scheduler._diffusion_kv_manager is not None
    scheduler.close()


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


@pytest.mark.parametrize(
    ("is_moe", "lora_backend", "expects_lora"),
    [
        (True, "peft", True),
        (True, "distill", False),
        (False, "peft", False),
    ],
)
def test_diffusion_config_enables_moe_backend_lora_selection_before_model_load(
    is_moe,
    lora_backend,
    expects_lora,
    monkeypatch,
) -> None:
    # The bridge is platform-neutral except on XPU, which builds it only for a
    # startup adapter (see test_xpu_moe_lora_bridge_requires_a_startup_adapter).
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: False)
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            is_moe=is_moe,
            lora_backend=lora_backend,
            max_cpu_loras=3,
        ),
    )

    assert (config.lora_config is not None) is expects_lora
    if expects_lora:
        assert config.lora_config.max_lora_rank == 512
        assert config.lora_config.max_loras == 1
        assert config.lora_config.max_cpu_loras == 3


@pytest.mark.parametrize(
    ("is_cuda", "is_xpu", "lora_path", "native_mxfp4", "expects_lora"),
    [
        (True, False, None, True, False),
        (True, False, None, False, True),
        (True, False, "/adapter", True, True),
        (False, True, None, True, False),
        (False, True, "/adapter", True, True),
        (False, False, None, False, True),
    ],
)
def test_online_mxfp4_moe_lora_requires_a_startup_adapter_on_accelerators(
    is_cuda,
    is_xpu,
    lora_path,
    native_mxfp4,
    expects_lora,
    monkeypatch,
) -> None:
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setattr(diffusion_vllm_config, "_supports_native_online_mxfp4_moe", lambda: native_mxfp4)
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=lora_path,
            max_cpu_loras=3,
            quantization_config=build_quant_config({"method": "online", "moe": "mxfp4"}),
        ),
    )

    assert (config.lora_config is not None) is expects_lora


@pytest.mark.parametrize(
    ("is_xpu", "lora_path", "expects_lora"),
    [
        (True, None, False),
        (True, "/adapter", True),
        (False, None, True),
    ],
)
def test_xpu_moe_lora_bridge_requires_a_startup_adapter(is_xpu, lora_path, expects_lora, monkeypatch, caplog) -> None:
    """On XPU a LoRAConfig would push every MoE layer off the native XPU experts onto
    the EMULATION backend, so the bridge is built only for a startup LoRA. This covers
    quantization schemes the online-MXFP4 gate does not (online MXFP8, BF16).

    Dropping the bridge also drops runtime MoE LoRA, so it has to be logged."""
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_cuda", lambda: not is_xpu)
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: is_xpu)
    with caplog.at_level(logging.INFO, logger="vllm_omni.diffusion.vllm_config"):
        config = diffusion_vllm_config.create_diffusion_vllm_config(
            torch.device("cpu"),
            _od_config(
                diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
                is_moe=True,
                lora_backend="peft",
                lora_path=lora_path,
                quantization_config=build_quant_config("mxfp8"),
            ),
        )

    assert (config.lora_config is not None) is expects_lora
    logged_xpu_gate = "Disabling MoE LoRA on XPU" in caplog.text
    assert logged_xpu_gate is not expects_lora


@pytest.mark.parametrize(
    ("moe_backend", "expects_lora"),
    [
        ("auto", False),
        ("marlin", True),
    ],
)
def test_online_mxfp4_moe_lora_respects_requested_backend(moe_backend, expects_lora, monkeypatch) -> None:
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(diffusion_vllm_config, "_supports_native_online_mxfp4_moe", lambda: True)

    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=None,
            moe_backend=moe_backend,
            quantization_config=build_quant_config({"method": "online", "moe": "mxfp4"}),
        ),
    )

    assert config.kernel_config.moe_backend == moe_backend
    assert (config.lora_config is not None) is expects_lora


@pytest.mark.parametrize(
    ("is_cuda", "is_xpu", "capability", "quant_supported", "expected"),
    [
        (True, False, DeviceCapability(10, 0), True, True),
        (True, False, DeviceCapability(12, 0), False, False),
        (True, False, DeviceCapability(9, 0), False, False),
        (True, False, None, False, False),
        (False, True, None, False, True),
        (False, False, None, False, False),
    ],
)
def test_online_mxfp4_native_backend_device_gate(
    is_cuda,
    is_xpu,
    capability,
    quant_supported,
    expected,
    monkeypatch,
) -> None:
    import vllm._custom_ops as vllm_ops

    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: is_xpu)
    monkeypatch.setattr(
        diffusion_vllm_config.current_omni_platform,
        "get_device_capability",
        lambda: capability,
    )
    queried_capabilities: list[int] = []

    def _quant_supported(device_capability: int) -> bool:
        queried_capabilities.append(device_capability)
        return quant_supported

    monkeypatch.setattr(vllm_ops, "mxfp4_experts_quant_supported", _quant_supported)

    assert diffusion_vllm_config._supports_native_online_mxfp4_moe() is expected
    if is_cuda and capability is not None:
        assert queried_capabilities == [capability.to_int()]
    else:
        assert queried_capabilities == []


def test_online_non_mxfp4_moe_lora_is_preserved(monkeypatch) -> None:
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(diffusion_vllm_config, "_supports_native_online_mxfp4_moe", lambda: True)

    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=None,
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
    ("quant_config", "native_fp4", "lora_path", "moe_backend", "expects_lora"),
    [
        (lambda: _modelopt_nvfp4_config(), True, None, "auto", False),
        (lambda: _modelopt_nvfp4_config(), True, None, "cutlass", False),
        (lambda: _modelopt_mixed_config("FP8", "NVFP4"), True, None, "auto", False),
        (lambda: _modelopt_mixed_config("NVFP4", "FP8"), True, None, "auto", True),
        (lambda: _modelopt_mixed_config("NVFP4", None), True, None, "auto", True),
        (lambda: _modelopt_nvfp4_config(), False, None, "auto", True),
        (lambda: _modelopt_nvfp4_config(), True, "/adapter", "auto", True),
        (lambda: _modelopt_nvfp4_config(), True, None, "marlin", True),
        (lambda: _modelopt_nvfp4_config("W4A16_NVFP4"), True, None, "auto", True),
        (lambda: _modelopt_mixed_config("FP8", "FP8"), True, None, "auto", True),
        (lambda: None, True, None, "auto", True),
    ],
)
def test_modelopt_nvfp4_moe_lora_requires_a_startup_adapter_on_native_devices(
    quant_config,
    native_fp4,
    lora_path,
    moe_backend,
    expects_lora,
    monkeypatch,
) -> None:
    from vllm.model_executor.layers.quantization.utils import nvfp4_utils

    # Exercise the CUDA NVFP4 policy independently of the XPU startup-adapter gate.
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(nvfp4_utils, "cutlass_fp4_supported", lambda: native_fp4)
    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=True,
            lora_backend="peft",
            lora_path=lora_path,
            moe_backend=moe_backend,
            quantization_config=quant_config(),
        ),
    )

    assert (config.lora_config is not None) is expects_lora


def test_online_mxfp4_moe_lora_gate_is_scoped_to_moe(monkeypatch) -> None:
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(diffusion_vllm_config, "_supports_native_online_mxfp4_moe", lambda: True)

    config = diffusion_vllm_config.create_diffusion_vllm_config(
        torch.device("cpu"),
        _od_config(
            diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            is_moe=False,
            lora_backend="peft",
            lora_path=None,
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
def test_moe_lora_token_capacity_uses_effective_diffusion_config(
    mode,
    configured_capacity,
    expected_capacity,
    monkeypatch,
) -> None:
    import vllm_omni.diffusion.worker.diffusion_worker as worker_module

    # XPU builds the MoE LoRA bridge only for a startup adapter; this test is about
    # the capacity the bridge gets, so keep it on.
    monkeypatch.setattr(diffusion_vllm_config.current_omni_platform, "is_xpu", lambda: False)
    od_config = _od_config(
        diffusion_kv_mode=mode,
        is_moe=True,
        lora_backend=worker_module.LoRABackend.PEFT,
        lora_path=None,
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


def test_moe_lora_token_capacity_is_skipped_without_lora_config(monkeypatch) -> None:
    import vllm_omni.diffusion.worker.diffusion_worker as worker_module

    od_config = _od_config(
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        is_moe=True,
        lora_backend=worker_module.LoRABackend.PEFT,
        lora_path=None,
        lora_scale=1.0,
        max_cpu_loras=1,
        max_num_batched_tokens=64,
    )
    vllm_config = diffusion_vllm_config.create_diffusion_vllm_config(torch.device("cpu"), od_config)
    vllm_config.lora_config = None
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

    assert manager_cls.call_args.kwargs["max_num_batched_tokens"] is None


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
    spec = FullAttentionSpec(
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
