# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.magi2 import magi_compile_boundaries
from vllm_omni.diffusion.models.magi2.common_layers import Magi2GroupedLinear, ModalityDispatcher
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2MoEConfig, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.layers import Magi2MultiHeadMoE, MultiModalityRMSNorm
from vllm_omni.diffusion.models.magi2.magi_compile_boundaries import (
    ATTEND_BOUNDARY_OP,
    MOE_BOUNDARY_OP,
    MOE_RESIDENT_BOUNDARY_OP,
    LightweightModalityDispatcher,
    bind_block_exec_context,
    install_layer_boundary_ops,
)
from vllm_omni.diffusion.models.magi2.magi_compile_integration import (
    Magi2CompilerSettings,
    _build_offloaded_layer_slice,
    _import_magi_compiler,
    _make_config_patch,
    install_magi2_preload_cpu_guard,
    is_magi2_cpu_offload_enabled,
    is_magi2_whole_block_enabled,
    maybe_compile_magi2_transformer,
    resolve_magi2_compiler_settings,
)
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import Magi2Pipeline, _validate_native_topology
from vllm_omni.diffusion.models.magi2.preview_data_proxy import Magi2DataProxy, Magi2PreviewDataProxyConfig
from vllm_omni.diffusion.models.magi2.sampler_magi2 import CFGConfig, Magi2PreviewSampler
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]

_ENV_KEYS = (
    "MAGI2_COMPILER_BACKEND",
    "MAGI2_MAGI_CUDAGRAPH",
    "MAGI2_MAGI_CUDAGRAPH_MODE",
    "MAGI2_MAGI_AOT",
    "MAGI2_MAGI_CPU_OFFLOAD",
    "MAGI2_MAGI_RESIDENT_RATIO",
    "MAGI2_MAGI_OFFLOAD_POLICY",
    "MAGI2_MAGI_KEEP_ON_DEVICE_MIB",
    "MAGI2_MAGI_WHOLE_BLOCK",
    "MAGI_COMPILE_CACHE_ROOT_DIR",
    "MAGI_COMPILE_BACKEND",
    "MAGI_COMPILE_TOPOLOGY_KEY",
)


def _require_magi_compiler() -> None:
    pytest.importorskip("magi_compiler", reason="magi_compiler is an optional external runtime package")


def _require_musa_device() -> torch.device:
    if not current_omni_platform.is_musa() or not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires an available MUSA accelerator")
    cap = current_omni_platform.get_device_capability()
    if cap is None or (int(cap[0]), int(cap[1])) < (3, 1):
        pytest.skip(f"requires MUSA S5000 (compute capability >= 3.1), got {cap}")
    return torch.device("musa", 0)


@pytest.fixture(autouse=True)
def _clean_magi_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@dataclass
class _ParallelStub:
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    sequence_parallel_size: int = 1
    ulysses_degree: int = 1
    ring_degree: int = 1
    allgather_degree: int = 1
    cfg_parallel_size: int = 1
    vae_patch_parallel_size: int = 1
    text_encoder_tp_size: int = 1
    enable_expert_parallel: bool = False
    expert_parallel_size: int | None = None
    use_hsdp: bool = False


@dataclass
class _TopologyStub:
    parallel_config: _ParallelStub = field(default_factory=_ParallelStub)
    diffusion_offload_config: object = None
    enable_cpu_offload: bool = False
    enable_layerwise_offload: bool = False
    enable_distributed_layerwise_offload: bool = False
    dlo_use_allgather: bool = True
    dlo_resident_layers: int = 0
    dlo_host_registration_limit_gib: float = 0.0
    host_weight_runtime_mode: str = "disabled"
    pin_cpu_memory: bool = True
    quantization_config: object = None
    cache_backend: str = "none"
    enforce_eager: bool = False
    custom_pipeline_args: dict[str, object] = field(default_factory=dict)
    additional_config: dict[str, object] = field(default_factory=dict)


def _tiny_magi_config(params_dtype: torch.dtype = torch.float32) -> Magi2PreviewConfig:
    return Magi2PreviewConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=4,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=32,
        intermediate_factor=2.0,
        multimodal_layers=(0,),
        params_dtype=params_dtype,
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=128,
            shared_expert_intermediate_size=128,
            modality_shared_expert_intermediate_size=128,
            layers=(1,),
        ),
    )


def _tiny_magi_model(seed: int = 17, params_dtype: torch.dtype = torch.float32) -> Magi2PreviewTransformer:
    model = Magi2PreviewTransformer(_tiny_magi_config(params_dtype))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=generator, dtype=param.dtype) * 0.02)
        for module in model.modules():
            if isinstance(module, MultiModalityRMSNorm):
                module.weight.zero_()
            elif isinstance(module, Magi2MultiHeadMoE):
                module.router.expert_bias.zero_()
                module.router.expert_bias_ema.zero_()
    model.eval()
    return model


def _tiny_magi_sampler(model: Magi2PreviewTransformer) -> Magi2PreviewSampler:
    return Magi2PreviewSampler(model, Magi2DataProxy(Magi2PreviewDataProxyConfig(time_channel_dim=32)))


def _sample_inputs(
    seed: int,
    *,
    txt_tokens: int = 4,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "latent": torch.randn(1, 16, 2, 1, 2, generator=gen).to(device=device, dtype=dtype),
        "audio_latent": torch.randn(1, 5, 16, generator=gen).to(device=device, dtype=dtype),
        "txt_feat": torch.randn(1, txt_tokens, 32, generator=gen).to(device=device, dtype=dtype),
        "null_txt_feat": torch.randn(1, 2, 32, generator=gen).to(device=device, dtype=dtype),
    }


@pytest.mark.cpu
def test_compiler_settings_defaults_env_and_config_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_magi2_compiler_settings() == Magi2CompilerSettings()
    assert not is_magi2_cpu_offload_enabled()

    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "none")
    monkeypatch.setenv("MAGI2_MAGI_CUDAGRAPH", "piecewise")
    monkeypatch.setenv("MAGI2_MAGI_AOT", "1")
    monkeypatch.setenv("MAGI2_MAGI_RESIDENT_RATIO", "0.45")
    monkeypatch.setenv("MAGI2_MAGI_OFFLOAD_POLICY", "heuristic")
    monkeypatch.setenv("MAGI2_MAGI_KEEP_ON_DEVICE_MIB", "512")

    env_resolved = resolve_magi2_compiler_settings()
    assert env_resolved.backend == "none"
    assert env_resolved.cudagraph_mode == "PIECEWISE"
    assert env_resolved.aot is True
    assert env_resolved.cpu_offload is False
    assert env_resolved.resident_ratio == pytest.approx(0.45)
    assert env_resolved.offload_policy == "HEURISTIC"
    assert env_resolved.keep_on_device_mib == 512

    stub = _TopologyStub(
        custom_pipeline_args={"magi2_compiler_backend": "magi"},
        additional_config={"magi2_compiler_backend": "torch", "magi2_magi_cudagraph": "FULL"},
    )
    cfg_resolved = resolve_magi2_compiler_settings(stub)
    assert cfg_resolved.backend == "magi"
    assert cfg_resolved.cudagraph_mode == "FULL"


@pytest.mark.cpu
def test_nested_deploy_config_overrides_legacy_flat_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "none")
    monkeypatch.setenv("MAGI2_MAGI_CUDAGRAPH", "NONE")
    stub = _TopologyStub(
        custom_pipeline_args={"magi2_compiler_backend": "torch"},
        additional_config={
            "magi2_compiler_backend": "torch",
            "diffusion": {
                "compilation": {"backend": "magi", "cudagraph_mode": "PIECEWISE", "whole_block": True},
                "offload": {
                    "enabled": False,
                    "resident_ratio": 0.45,
                    "policy": "HEURISTIC",
                    "keep_on_device_mib": 512,
                },
            },
        },
    )

    resolved = resolve_magi2_compiler_settings(stub)

    assert resolved.backend == "magi"
    assert resolved.cudagraph_mode == "PIECEWISE"
    assert resolved.cpu_offload is False
    assert resolved.resident_ratio == pytest.approx(0.45)
    assert resolved.offload_policy == "HEURISTIC"
    assert resolved.keep_on_device_mib == 512
    assert is_magi2_whole_block_enabled(resolved, stub) is True


@pytest.mark.cpu
def test_nested_offload_rejects_non_magi_backend() -> None:
    stub = _TopologyStub(
        additional_config={
            "diffusion": {
                "compilation": {"backend": "torch"},
                "offload": {"enabled": True},
            }
        }
    )

    with pytest.raises(ValueError, match="additional_config.diffusion.offload.enabled=True"):
        resolve_magi2_compiler_settings(stub)


@pytest.mark.cpu
def test_nested_whole_block_and_offload_are_incompatible() -> None:
    stub = _TopologyStub(
        additional_config={
            "diffusion": {
                "compilation": {"backend": "magi", "whole_block": True},
                "offload": {"enabled": True},
            }
        }
    )

    with pytest.raises(ValueError, match="whole_block=True cannot be combined"):
        resolve_magi2_compiler_settings(stub)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("stub", "env", "message"),
    [
        (
            _TopologyStub(additional_config={"diffusion": {"compilation": {"whole_block": True}}}),
            {"MAGI2_COMPILER_BACKEND": "torch"},
            "whole_block=True requires the resolved compiler backend",
        ),
        (
            _TopologyStub(additional_config={"diffusion": {"compilation": {"whole_block": True}}}),
            {},
            "whole_block=True requires the resolved compiler backend",
        ),
        (
            _TopologyStub(additional_config={"diffusion": {"compilation": {"backend": "magi", "whole_block": True}}}),
            {"MAGI2_MAGI_CPU_OFFLOAD": "1"},
            "whole_block=True cannot be combined with resolved offload",
        ),
    ],
)
def test_nested_whole_block_rejects_mixed_source_incompatible_resolution(
    monkeypatch: pytest.MonkeyPatch,
    stub: _TopologyStub,
    env: dict[str, str],
    message: str,
) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(ValueError, match=message):
        resolve_magi2_compiler_settings(stub)


@pytest.mark.cpu
def test_stage_projected_nested_whole_block_uses_resolved_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "torch")
    config = SimpleNamespace(
        stage={"engine_extras": {"additional_config": {"diffusion": {"compilation": {"whole_block": True}}}}}
    )

    with pytest.raises(ValueError, match="whole_block=True requires the resolved compiler backend"):
        resolve_magi2_compiler_settings(config)


@pytest.mark.cpu
def test_compiler_opt_out_routes_keep_magi_compiler_lazy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torch and eager opt-out routes must not import or configure MagiCompiler."""

    import sys

    import torch._inductor

    saved_magi_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "magi_compiler" or name.startswith("magi_compiler.")
    }
    for name in saved_magi_modules:
        sys.modules.pop(name, None)

    standalone_compile = getattr(torch._inductor, "standalone_compile", None)
    inductor_emulate_precision_casts = getattr(torch._inductor.config, "emulate_precision_casts", None)
    try:
        monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "magi")

        torch_config = _TopologyStub(additional_config={"magi2_compiler_backend": "torch"})
        resolved_torch = resolve_magi2_compiler_settings(torch_config)
        assert resolved_torch.backend == "torch"
        assert maybe_compile_magi2_transformer(_tiny_magi_model(), settings=resolved_torch) is False

        monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "none")
        resolved_none = resolve_magi2_compiler_settings()
        assert resolved_none.backend == "none"
        assert maybe_compile_magi2_transformer(_tiny_magi_model(), settings=resolved_none) is True

        assert not any(name == "magi_compiler" or name.startswith("magi_compiler.") for name in sys.modules)
        assert getattr(torch._inductor, "standalone_compile", None) is standalone_compile
        assert getattr(torch._inductor.config, "emulate_precision_casts", None) == inductor_emulate_precision_casts
    finally:
        for name in list(sys.modules):
            if name == "magi_compiler" or name.startswith("magi_compiler."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_magi_modules)


@pytest.mark.cpu
def test_cpu_offload_settings_implicit_upgrade_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAGI2_MAGI_CPU_OFFLOAD", "1")
    resolved = resolve_magi2_compiler_settings()
    assert resolved.cpu_offload is True
    assert resolved.backend == "magi"

    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "torch")
    with pytest.raises(ValueError, match="requires MAGI2_COMPILER_BACKEND='magi'"):
        resolve_magi2_compiler_settings()

    monkeypatch.delenv("MAGI2_COMPILER_BACKEND")
    with pytest.raises(ValueError, match="enforce_eager=True"):
        resolve_magi2_compiler_settings(_TopologyStub(enforce_eager=True))

    monkeypatch.setenv("MAGI2_MAGI_RESIDENT_RATIO", "1.5")
    with pytest.raises(ValueError, match="MAGI2_MAGI_RESIDENT_RATIO"):
        resolve_magi2_compiler_settings()


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("parallel", "expected_world"),
    [
        (_ParallelStub(), 1),
        (_ParallelStub(sequence_parallel_size=2, ulysses_degree=2), 2),
        (_ParallelStub(cfg_parallel_size=2), 2),
        (_ParallelStub(tensor_parallel_size=2), 2),
        (_ParallelStub(sequence_parallel_size=4, ulysses_degree=4), 4),
        (_ParallelStub(cfg_parallel_size=2, sequence_parallel_size=4, ulysses_degree=4), 8),
    ],
)
def test_validate_native_topology_allows_1_2_4_8_workers_under_magi_cpu_offload(
    monkeypatch: pytest.MonkeyPatch,
    parallel: _ParallelStub,
    expected_world: int,
) -> None:
    ws = (
        parallel.data_parallel_size
        * parallel.cfg_parallel_size
        * parallel.tensor_parallel_size
        * parallel.sequence_parallel_size
    )
    assert ws == expected_world

    stub = _TopologyStub(parallel_config=parallel)
    if expected_world in {1, 2}:
        with pytest.raises(ValueError, match="qualified for one worker with ordinary layerwise"):
            _validate_native_topology(stub)  # type: ignore[arg-type]

    monkeypatch.setenv("MAGI2_MAGI_CPU_OFFLOAD", "1")
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.pipeline_magi2.ensure_magi2_compiler_available",
        lambda _settings: None,
    )
    _validate_native_topology(stub)  # type: ignore[arg-type]


@pytest.mark.cpu
def test_validate_native_topology_rejects_invalid_combinations_under_magi_cpu_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAGI2_MAGI_CPU_OFFLOAD", "1")
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.pipeline_magi2.ensure_magi2_compiler_available",
        lambda _settings: None,
    )

    with pytest.raises(ValueError, match="qualified for one worker"):
        _validate_native_topology(
            _TopologyStub(  # type: ignore[arg-type]
                parallel_config=_ParallelStub(cfg_parallel_size=2, sequence_parallel_size=3, ulysses_degree=3)
            )
        )

    with pytest.raises(ValueError, match="cannot be combined with vLLM-Omni offload"):
        _validate_native_topology(_TopologyStub(enable_layerwise_offload=True))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="cannot be combined with HSDP"):
        _validate_native_topology(
            _TopologyStub(  # type: ignore[arg-type]
                parallel_config=_ParallelStub(sequence_parallel_size=4, ulysses_degree=4, use_hsdp=True)
            )
        )

    with pytest.raises(ValueError, match="cannot be combined with cache_backend"):
        _validate_native_topology(_TopologyStub(cache_backend="cache_dit"))  # type: ignore[arg-type]

    monkeypatch.delenv("MAGI2_MAGI_CPU_OFFLOAD", raising=False)
    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "magi")
    monkeypatch.setenv("MAGI2_MAGI_WHOLE_BLOCK", "1")
    with pytest.raises(ValueError, match="cannot be combined with cache_backend"):
        _validate_native_topology(
            _TopologyStub(  # type: ignore[arg-type]
                parallel_config=_ParallelStub(sequence_parallel_size=4, ulysses_degree=4),
                cache_backend="cache_dit",
            )
        )
    with pytest.raises(ValueError, match="cannot be combined with vLLM-Omni offload"):
        _validate_native_topology(_TopologyStub(enable_layerwise_offload=True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be combined with vLLM-Omni offload"):
        _validate_native_topology(
            _TopologyStub(  # type: ignore[arg-type]
                parallel_config=_ParallelStub(data_parallel_size=2, sequence_parallel_size=4, ulysses_degree=4),
                enable_distributed_layerwise_offload=True,
            )
        )
    with pytest.raises(ValueError, match="cannot be combined with HSDP"):
        _validate_native_topology(
            _TopologyStub(  # type: ignore[arg-type]
                parallel_config=_ParallelStub(sequence_parallel_size=4, ulysses_degree=4, use_hsdp=True)
            )
        )


@pytest.mark.cpu
def test_pipeline_setup_compile_routes_magi_none_and_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_calls: list[dict[str, object]] = []

    class _DummyTransformer(nn.Module):
        def compile_regions(self, **kwargs: object) -> None:
            torch_calls.append(dict(kwargs))

    pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(pipe)
    pipe.device_str = "cpu"
    pipe.od_config = OmniDiffusionConfig(
        model="sand-ai/MAGI-2-preview",
        model_class_name="Magi2Pipeline",
        diffusion_compile_dynamic=True,
    )
    pipe.transformer = _DummyTransformer()  # type: ignore[assignment]

    with patch(
        "vllm_omni.diffusion.models.magi2.magi_compile_integration._ensure_dynamo_autocast_constant_fold"
    ) as setup:
        pipe.setup_compile()
        assert len(torch_calls) == 1

        monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "none")
        pipe.setup_compile()
        assert len(torch_calls) == 1
        setup.assert_not_called()

    real_model = _tiny_magi_model(seed=13)
    real_pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(real_pipe)
    real_pipe.device_str = "cpu"
    real_pipe.od_config = OmniDiffusionConfig(
        model="sand-ai/MAGI-2-preview",
        model_class_name="Magi2Pipeline",
        diffusion_compile_dynamic=True,
        custom_pipeline_args={"magi2_compiler_backend": "torch"},
    )
    real_pipe.transformer = real_model
    compile_calls: list[object] = []

    def _fake_torch_compile(fn: object, **kw: object) -> object:
        compile_calls.append(kw)
        return fn

    monkeypatch.setattr(torch, "compile", _fake_torch_compile)
    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "none")
    real_pipe.setup_compile()
    assert len(compile_calls) == 7
    compile_calls.clear()
    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "magi")
    real_pipe.setup_compile()
    assert len(compile_calls) == 7


@pytest.mark.cpu
def test_split_free_multimodal_rmsnorm_and_grouped_linear_match_dispatch_fallback() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    modality_mapping = torch.tensor([2, 0, 1, 0, 2, 1], dtype=torch.int64)
    full_disp = ModalityDispatcher(modality_mapping, 3)
    permuted_x = torch.randn(6, 32, generator=gen, dtype=torch.bfloat16)

    light_without_perm = LightweightModalityDispatcher(
        full_disp.permute_mapping,
        full_disp.inv_permute_mapping,
        full_disp.group_size_cpu,
        full_disp.num_modalities,
        permuted_modality_mapping=None,
    )

    norm = MultiModalityRMSNorm(32, num_modality=3)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(norm.weight.shape, generator=gen, dtype=torch.float32) * 0.1)
    norm_fast = norm(permuted_x, full_disp)
    norm_ref = norm(permuted_x, light_without_perm)  # type: ignore[arg-type]
    torch.testing.assert_close(norm_fast, norm_ref, rtol=0.0, atol=0.0)

    grouped = Magi2GroupedLinear(32, 24, num_experts=3, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        grouped.weight.copy_(torch.randn(grouped.weight.shape, generator=gen, dtype=torch.bfloat16) * 0.1)
        assert grouped.bias is not None
        grouped.bias.copy_(torch.randn(grouped.bias.shape, generator=gen, dtype=torch.bfloat16) * 0.1)
    lin_fast = grouped(permuted_x, full_disp)
    lin_ref = grouped(permuted_x, light_without_perm)  # type: ignore[arg-type]
    torch.testing.assert_close(lin_fast, lin_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu
def test_boundary_custom_ops_work_without_magi_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    ref_model = _tiny_magi_model(seed=19)
    bounded_model = _tiny_magi_model(seed=19)

    for layer in bounded_model.block.layers:
        install_layer_boundary_ops(layer, pass_moe_weights=False)

    ref_sampler = _tiny_magi_sampler(ref_model)
    bounded_sampler = _tiny_magi_sampler(bounded_model)

    step_ref = ref_sampler.prepare_model_input(
        **_sample_inputs(3, txt_tokens=4),
        t=torch.tensor([900.0]),
        cfg_config=CFGConfig(),
    )
    step_bounded = bounded_sampler.prepare_model_input(
        **_sample_inputs(3, txt_tokens=4),
        t=torch.tensor([900.0]),
        cfg_config=CFGConfig(),
    )

    packed = bounded_sampler.data_proxy.process_input(step_bounded)
    with torch.inference_mode():
        ref_out = ref_sampler.forward(step_ref)
        unbound_out = bounded_sampler.forward(step_bounded)
        with bind_block_exec_context(packed.model_args[3], [packed.model_args[0].shape[0]]):
            bound_out = bounded_sampler.forward(step_bounded)

    torch.testing.assert_close(unbound_out[0], ref_out[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(unbound_out[1], ref_out[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(bound_out[0], ref_out[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(bound_out[1], ref_out[1], rtol=0.0, atol=0.0)
    assert ATTEND_BOUNDARY_OP in magi_compile_boundaries.MAGI2_SPLITTING_OPS
    assert MOE_BOUNDARY_OP in magi_compile_boundaries.MAGI2_SPLITTING_OPS
    assert MOE_RESIDENT_BOUNDARY_OP in magi_compile_boundaries.MAGI2_SPLITTING_OPS

    import gc
    import weakref

    ephemeral_model = _tiny_magi_model(seed=29)
    attn_weak = weakref.ref(ephemeral_model.block.layers[0].attention)
    moe_weak = weakref.ref(ephemeral_model.block.layers[1].mlp.moe_mlp)  # type: ignore[arg-type]
    attn_before = set(magi_compile_boundaries._ATTN_BOUNDARY_REGISTRY)
    moe_before = set(magi_compile_boundaries._MOE_BOUNDARY_REGISTRY)
    for layer in ephemeral_model.block.layers:
        install_layer_boundary_ops(layer, pass_moe_weights=True)
    attn_ids = set(magi_compile_boundaries._ATTN_BOUNDARY_REGISTRY) - attn_before
    assert len(attn_ids) == len(ephemeral_model.block.layers)
    moe_ids = set(magi_compile_boundaries._MOE_BOUNDARY_REGISTRY) - moe_before
    assert len(moe_ids) == 1
    del layer
    del ephemeral_model
    gc.collect()
    assert attn_weak() is None
    assert moe_weak() is None
    assert attn_ids.isdisjoint(magi_compile_boundaries._ATTN_BOUNDARY_REGISTRY)
    assert moe_ids.isdisjoint(magi_compile_boundaries._MOE_BOUNDARY_REGISTRY)


@pytest.mark.cpu
def test_bound_attention_traces_without_magi_compiler() -> None:
    from vllm_omni.diffusion.models.magi2.attention import VarlenHandler

    model = _tiny_magi_model(seed=19)
    layer = model.block.layers[0]
    inputs = torch.randn(3, 8, 4, 64, generator=torch.Generator().manual_seed(0))
    q, k, v = inputs.unbind()
    cu = torch.tensor([0, 8], dtype=torch.int32)
    varlen = VarlenHandler(cu, cu, 8, 8)
    with torch.inference_mode():
        expected = layer.attention.attend(q, k, v, varlen, [8])
        install_layer_boundary_ops(layer, pass_moe_weights=False)
        compiled = torch.compile(layer.attention.attend, backend="eager", fullgraph=True)
        with bind_block_exec_context(varlen, [8]):
            actual = compiled(q, k, v, varlen, [8])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cpu
def test_conditioning_invalidates_peer_graphs_only_when_staging() -> None:
    pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(pipe)
    pipe._is_output_rank = False
    pipe._transformer_is_layerwise_offloaded = False
    pipe.transformer = _tiny_magi_model()
    pipe.transformer.block._magi2_graph_manager = manager = object()
    pipe._text_encoder_tp = 2
    with pipe._conditioning_memory_window():
        assert pipe.transformer.block._magi2_graph_manager is manager
    pipe._text_encoder_tp = 1
    with patch.object(pipe.transformer, "to") as move, pipe._conditioning_memory_window():
        assert not hasattr(pipe.transformer.block, "_magi2_graph_manager")
    move.assert_not_called()


@pytest.mark.cpu
def test_preload_cpu_guard_and_conditioning_memory_window_without_magi_compiler() -> None:
    model = _tiny_magi_model(seed=31)
    install_magi2_preload_cpu_guard(model)

    model.to("meta")
    assert next(model.pre_adapter.parameters()).device.type == "meta"
    assert next(model.post_adapter.parameters()).device.type == "meta"
    assert all(p.device.type == "cpu" for p in model.block.parameters())

    fresh_model = _tiny_magi_model(seed=31)
    install_magi2_preload_cpu_guard(fresh_model)
    fresh_model.to(dtype=torch.bfloat16)
    assert next(fresh_model.block.parameters()).dtype == torch.bfloat16

    to_calls: list[object] = []

    class _SpyTransformer(nn.Module):
        def to(self, *args: object, **kwargs: object):
            to_calls.append((args, kwargs))
            return self

    pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(pipe)
    pipe._is_output_rank = True
    pipe._transformer_is_layerwise_offloaded = False
    pipe._transformer_is_hsdp = False
    pipe._transformer_is_magi_offloaded = True
    pipe._text_encoder_tp = 1
    pipe.device_str = "cpu"
    pipe.transformer = _SpyTransformer()  # type: ignore[assignment]

    with pipe._conditioning_memory_window():
        pass
    assert to_calls == []


@pytest.mark.cpu
def test_missing_magi_compiler_raises_clear_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def _deny_magi(name: str, *args: object, **kwargs: object):
        if name == "magi_compiler" or name.startswith("magi_compiler."):
            raise ModuleNotFoundError("No module named 'magi_compiler'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _deny_magi)
    with pytest.raises(ImportError, match="MagiCompiler is required"):
        _import_magi_compiler()

    monkeypatch.setenv("MAGI2_MAGI_CPU_OFFLOAD", "1")
    with pytest.raises(ImportError, match="MagiCompiler is required"):
        _validate_native_topology(_TopologyStub())  # type: ignore[arg-type]

    monkeypatch.delenv("MAGI2_MAGI_CPU_OFFLOAD", raising=False)
    monkeypatch.setenv("MAGI2_COMPILER_BACKEND", "magi")
    with pytest.raises(ImportError, match="MagiCompiler is required"):
        _validate_native_topology(
            _TopologyStub(parallel_config=_ParallelStub(sequence_parallel_size=4, ulysses_degree=4))  # type: ignore[arg-type]
        )

    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "supports_torch_inductor", lambda: False)
    with pytest.raises(ValueError, match="TorchInductor-capable platform"):
        _validate_native_topology(
            _TopologyStub(parallel_config=_ParallelStub(sequence_parallel_size=4, ulysses_degree=4))  # type: ignore[arg-type]
        )

    class _DummyOffloadTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = nn.Module()

        def load_weights(self, weights: object) -> set[str]:
            del weights
            return {"pre_adapter.weight"}

    fail_pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(fail_pipe)
    fail_pipe._transformer_is_magi_offloaded = True
    fail_pipe.transformer = _DummyOffloadTransformer()  # type: ignore[assignment]
    setup_called = 0

    def _boom() -> None:
        nonlocal setup_called
        setup_called += 1
        raise RuntimeError("simulated cpu offload setup failure")

    fail_pipe.setup_compile = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated cpu offload setup failure"):
        fail_pipe.load_weights([("transformer.pre_adapter.weight", torch.zeros(1))])
    assert setup_called == 1

    with pytest.raises(RuntimeError, match="CPU offload was not initialized"):
        fail_pipe._evaluate_preview(prompt="test", image=None, width=448, height=256, num_inference_steps=1)


@pytest.mark.cpu
def test_magi_regional_compilation_matches_eager_and_supports_multiple_live_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_magi_compiler()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")

    eager_model = _tiny_magi_model(seed=23)
    compiled_model = _tiny_magi_model(seed=23)
    second_compiled_model = _tiny_magi_model(seed=23)

    eager_sampler = _tiny_magi_sampler(eager_model)
    compiled_sampler = _tiny_magi_sampler(compiled_model)
    second_sampler = _tiny_magi_sampler(second_compiled_model)

    steps_eager = [
        eager_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=4), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(2, txt_tokens=7), t=torch.tensor([250.0]), cfg_config=CFGConfig()
        ),
    ]
    steps_comp = [
        compiled_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        compiled_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=4), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
        compiled_sampler.prepare_model_input(
            **_sample_inputs(2, txt_tokens=7), t=torch.tensor([250.0]), cfg_config=CFGConfig()
        ),
    ]

    with torch.inference_mode():
        eager_settings = Magi2CompilerSettings(backend="none")
        assert maybe_compile_magi2_transformer(eager_model, settings=eager_settings)
        expected = [eager_sampler.forward(step) for step in steps_eager]

        magi_settings = Magi2CompilerSettings(
            backend="magi",
            cudagraph_mode="NONE",
            aot=False,
            cache_root_dir=str(tmp_path / "magi_regional_cache"),
        )
        torch._dynamo.reset()
        assert maybe_compile_magi2_transformer(
            compiled_model,
            settings=magi_settings,
            options={"emulate_precision_casts": True},
        )
        actual = [compiled_sampler.forward(step) for step in steps_comp]

        assert maybe_compile_magi2_transformer(second_compiled_model, settings=magi_settings)
        step_second = second_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        )
        second_out = second_sampler.forward(step_second)

    for (vid_act, aud_act), (vid_exp, aud_exp) in zip(actual, expected, strict=True):
        torch.testing.assert_close(vid_act, vid_exp, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(aud_act, aud_exp, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(second_out[0], expected[0][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(second_out[1], expected[0][1], rtol=1e-4, atol=1e-4)


@pytest.mark.cpu
def test_magi_cpu_offload_apply_hook_and_prefix_budget(tmp_path: Path) -> None:
    _require_magi_compiler()

    fresh_model = _tiny_magi_model(seed=31)
    install_magi2_preload_cpu_guard(fresh_model)

    settings = Magi2CompilerSettings(
        backend="magi",
        cpu_offload=True,
        resident_ratio=0.3,
        offload_policy="COST_EFFECTIVE",
        keep_on_device_mib=0,
        cache_root_dir=str(tmp_path / "magi_offload_hook_cache"),
    )
    assert maybe_compile_magi2_transformer(fresh_model, settings=settings, target_device=None)
    assert not getattr(fresh_model.block, "_magi2_preload_guard_installed", False)

    moved_adapters: list[int] = []
    orig_pre_apply = fresh_model.pre_adapter._apply

    def _spy_pre_apply(fn, recurse: bool = True):
        moved_adapters.append(1)
        return orig_pre_apply(fn, recurse=recurse)

    fresh_model.pre_adapter._apply = _spy_pre_apply  # type: ignore[method-assign]
    fake_accel_probe = torch.empty(0, dtype=torch.float32, device="cpu")

    class _FakeCudaProbeTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _fake_to_fn(t: torch.Tensor) -> torch.Tensor:
        if t.numel() == 0 and t.device.type == "cpu":
            return fake_accel_probe.as_subclass(_FakeCudaProbeTensor)
        return t

    with patch.object(torch.Tensor, "pin_memory", lambda self, *a, **kw: self):
        fresh_model.to(device="cpu")
        _fake_to_fn.__qualname__ = "Module.to.<locals>.convert"
        fresh_model._apply(_fake_to_fn)

    assert moved_adapters
    assert getattr(fresh_model.block, "_magi_offloaded_once", False) is True
    assert all(p.device.type == "cpu" for p in fresh_model.block.parameters())

    budget_model = _tiny_magi_model(seed=41)
    layer0_bytes = sum(t.numel() * t.element_size() for t in budget_model.block.layers[0].parameters())
    layer1_bytes = sum(t.numel() * t.element_size() for t in budget_model.block.layers[1].parameters())
    total_mib_needed = (layer0_bytes // (1024 * 1024)) + 1
    if layer0_bytes + layer1_bytes <= total_mib_needed * 1024 * 1024:
        budget_model.block.layers[1].register_buffer("_budget_pad", torch.zeros(600_000, dtype=torch.float32))
        total_mib_needed = 2

    prefix_settings = Magi2CompilerSettings(
        backend="magi",
        cpu_offload=True,
        keep_on_device_mib=total_mib_needed,
        cache_root_dir=str(tmp_path / "magi_prefix_cache"),
    )
    assert maybe_compile_magi2_transformer(budget_model, settings=prefix_settings, target_device=None)
    offloaded_slice = getattr(budget_model.block, "_magi2_offloaded_slice", None)
    assert offloaded_slice is not None
    assert len(offloaded_slice.layers) == 1
    assert offloaded_slice.layers[0] is budget_model.block.layers[1]


@pytest.mark.cpu
def test_whole_block_piecewise_compile_splits_boundaries_without_cpu_branch_mistracing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_magi_compiler()
    from magi_compiler.utils import compilation_counter

    from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe as cuda_mh_moe
    from vllm_omni.diffusion.models.magi2.layers.musa import mh_moe as musa_mh_moe
    from vllm_omni.diffusion.models.magi2.layers.native import mh_moe as native_mh_moe

    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")

    eager_model = _tiny_magi_model(seed=53)
    offload_traced_model = _tiny_magi_model(seed=53)

    eager_sampler = _tiny_magi_sampler(eager_model)
    traced_sampler = _tiny_magi_sampler(offload_traced_model)

    orig_torch_moe = native_mh_moe.torch_mh_moe_forward
    moe_eager_calls = 0
    attend_eager_calls = 0

    def _guarded_torch_moe(*args, **kwargs):
        assert not torch.compiler.is_compiling(), "Dynamo must not trace inside torch_mh_moe_forward"
        return orig_torch_moe(*args, **kwargs)

    for moe_backend_mod in (native_mh_moe, cuda_mh_moe, musa_mh_moe):
        if hasattr(moe_backend_mod, "torch_mh_moe_forward"):
            monkeypatch.setattr(moe_backend_mod, "torch_mh_moe_forward", _guarded_torch_moe)

    for layer in offload_traced_model.block.layers:
        raw_attend = layer.attention.attend

        def _guarded_attend(*args, _raw=raw_attend, **kwargs):
            nonlocal attend_eager_calls
            assert not torch.compiler.is_compiling(), "Dynamo must not trace inside Magi2Attention.attend"
            attend_eager_calls += 1
            return _raw(*args, **kwargs)

        layer.attention.attend = _guarded_attend  # type: ignore[method-assign]
        moe_mod = getattr(layer.mlp, "moe_mlp", None)
        if isinstance(moe_mod, nn.Module):
            raw_moe = moe_mod.forward

            def _guarded_moe(*args, _raw=raw_moe, **kwargs):
                nonlocal moe_eager_calls
                assert not torch.compiler.is_compiling(), "Dynamo must not trace inside Magi2MultiHeadMoE.forward"
                moe_eager_calls += 1
                return _raw(*args, **kwargs)

            moe_mod.forward = _guarded_moe  # type: ignore[method-assign]

        install_layer_boundary_ops(layer)

    settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="NONE",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_block_split_cache"),
    )
    compiled_slice = _build_offloaded_layer_slice(
        list(offload_traced_model.block.layers),
        settings,
        permute_io=True,
        enable_cpu_offload=False,
    )
    offload_traced_model.block.forward = compiled_slice.forward  # type: ignore[method-assign]

    steps_ref = [
        eager_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=6), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
    ]
    steps_traced = [
        traced_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
        ),
        traced_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=6), t=torch.tensor([450.0]), cfg_config=CFGConfig()
        ),
    ]

    torch._dynamo.reset()
    piecewise_before = compilation_counter.num_piecewise_graphs_seen
    capturable_before = compilation_counter.num_piecewise_capturable_graphs_seen

    with torch.inference_mode():
        expected = [eager_sampler.forward(s) for s in steps_ref]
        first_actual = traced_sampler.forward(steps_traced[0])
        piecewise_after_first = compilation_counter.num_piecewise_graphs_seen
        capturable_after_first = compilation_counter.num_piecewise_capturable_graphs_seen
        second_actual = traced_sampler.forward(steps_traced[1])
        actual = [first_actual, second_actual]

    piecewise_delta = piecewise_after_first - piecewise_before
    capturable_delta = capturable_after_first - capturable_before
    passes = piecewise_delta // 7
    assert passes >= 1 and piecewise_delta == 7 * passes
    assert capturable_delta == 4 * passes
    assert compilation_counter.num_piecewise_graphs_seen == piecewise_after_first
    assert compilation_counter.num_piecewise_capturable_graphs_seen == capturable_after_first
    assert attend_eager_calls == 4
    assert moe_eager_calls == 2

    for (vid_act, aud_act), (vid_exp, aud_exp) in zip(actual, expected, strict=True):
        torch.testing.assert_close(vid_act, vid_exp, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(aud_act, aud_exp, rtol=1e-4, atol=1e-4)

    moe_layer = offload_traced_model.block.layers[1]
    moe_mod = moe_layer.mlp.moe_mlp
    moe_mod._bf16_packed_w13 = torch.zeros(1)
    moe_mod._bf16_packed_w13_key = ("sentinel",)
    moe_id, moe_entry = next(
        (k, v) for k, v in magi_compile_boundaries._MOE_BOUNDARY_REGISTRY.items() if v.moe_ref() is moe_mod
    )
    orig_w_down = moe_mod.W_down
    cloned_tensors = []
    for owner_ref, name, is_p in moe_entry.slots:
        owner = owner_ref()
        assert owner is not None
        slot_tensor = (owner._parameters if is_p else owner._buffers)[name]
        assert slot_tensor is not None
        cloned_tensors.append(slot_tensor.detach().clone())
    routed_in = torch.randn(6, 256)
    packed_step = traced_sampler.data_proxy.process_input(steps_traced[0])
    with bind_block_exec_context(packed_step.model_args[3], [6]):
        _ = torch.ops.magi2_compile.moe_boundary(routed_in, cloned_tensors, moe_id)
    assert moe_mod.W_down is orig_w_down
    assert moe_mod._bf16_packed_w13 is None
    assert moe_mod._bf16_packed_w13_key is None


@pytest.mark.cpu
def test_static_regions_disable_dynamic_dim_inference() -> None:
    model = _tiny_magi_model()
    sampler = _tiny_magi_sampler(model)
    settings = Magi2CompilerSettings(backend="magi", cudagraph_mode="NONE")
    compiled_regions = []

    def compile_region(region, *, dynamic_arg_dims, **kwargs):
        assert dynamic_arg_dims
        assert all(dims == [] for dims in dynamic_arg_dims.values())
        compiled_regions.append(region)
        return region

    with patch(
        "vllm_omni.diffusion.models.magi2.magi_compile_integration._import_magi_compiler",
        return_value=(compile_region, None, None, None, None, None),
    ):
        assert maybe_compile_magi2_transformer(model, settings=settings, dynamic=False)
        step = sampler.prepare_model_input(**_sample_inputs(0), t=torch.tensor([900.0]), cfg_config=CFGConfig())
        with torch.inference_mode():
            sampler.forward(step)
    assert len(compiled_regions) == 2 + sum(len(layer.region_methods) for layer in model.block.layers)


@pytest.mark.cpu
def test_static_whole_block_decorator_failure_preserves_eager_methods() -> None:
    model = _tiny_magi_model()
    settings = Magi2CompilerSettings(backend="magi", cudagraph_mode="FULL")
    modules = (model.pre_adapter, model.post_adapter, model.block, model.block.layers[1].mlp.moe_mlp)
    forwards = [module.forward for module in modules]
    attends = [layer.attention.attend for layer in model.block.layers]

    def reject_compile(*, dynamic_arg_dims, **kwargs):
        assert dynamic_arg_dims == {"hidden_states": []}
        raise RuntimeError("compiler setup failed")

    with (
        patch(
            "vllm_omni.diffusion.models.magi2.magi_compile_integration._import_magi_compiler",
            return_value=(reject_compile, None, None, None, None, None),
        ),
        pytest.raises(RuntimeError, match="compiler setup failed"),
    ):
        maybe_compile_magi2_transformer(model, settings=settings, dynamic=False)
    assert [module.forward for module in modules] == forwards
    assert [layer.attention.attend for layer in model.block.layers] == attends
    assert not hasattr(model.block, "_magi2_whole_block")


@pytest.mark.cpu
def test_whole_block_full_cudagraph_keeps_adapters_uncaptured_and_preserves_static_topology(
    tmp_path: Path,
) -> None:
    _require_magi_compiler()
    from magi_compiler.config import CompileConfig, CudaGraphMode
    from magi_compiler.utils import compilation_counter

    full_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="FULL",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_full_cfg_cache"),
    )
    adapter_conf = _make_config_patch(
        full_settings,
        enable_cpu_offload=False,
        with_splitting_ops=False,
        allow_cudagraph=False,
    )(CompileConfig())
    block_conf = _make_config_patch(
        full_settings,
        enable_cpu_offload=False,
        with_splitting_ops=True,
        allow_cudagraph=True,
    )(CompileConfig())
    assert adapter_conf.cudagraph_mode == CudaGraphMode.NONE  # type: ignore[attr-defined]
    assert block_conf.cudagraph_mode == CudaGraphMode.FULL  # type: ignore[attr-defined]

    model = _tiny_magi_model(seed=61)
    assert maybe_compile_magi2_transformer(model, settings=full_settings, dynamic=False)
    assert getattr(model.block, "_magi2_whole_block", None) is not None

    static_none_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="NONE",
        aot=False,
        cache_root_dir=str(tmp_path / "magi_static_none_cache"),
    )
    static_eager = _tiny_magi_model(seed=62)
    static_eager_sampler = _tiny_magi_sampler(static_eager)
    static_model = _tiny_magi_model(seed=62)
    static_sampler = _tiny_magi_sampler(static_model)
    assert maybe_compile_magi2_transformer(static_model, settings=static_none_settings, dynamic=False)
    step0 = static_sampler.prepare_model_input(
        **_sample_inputs(0, txt_tokens=4), t=torch.tensor([900.0]), cfg_config=CFGConfig()
    )
    step1 = static_sampler.prepare_model_input(
        **_sample_inputs(1, txt_tokens=4), t=torch.tensor([450.0]), cfg_config=CFGConfig()
    )
    step2_other_shape = static_sampler.prepare_model_input(
        **_sample_inputs(2, txt_tokens=7), t=torch.tensor([250.0]), cfg_config=CFGConfig()
    )
    step2_eager = static_eager_sampler.prepare_model_input(
        **_sample_inputs(2, txt_tokens=7), t=torch.tensor([250.0]), cfg_config=CFGConfig()
    )
    with torch.inference_mode():
        _ = static_sampler.forward(step0)
        seen_after_step0 = compilation_counter.num_models_seen
        _ = static_sampler.forward(step1)
        assert compilation_counter.num_models_seen == seen_after_step0
        vid_s2, aud_s2 = static_sampler.forward(step2_other_shape)
        vid_e2, aud_e2 = static_eager_sampler.forward(step2_eager)
        assert compilation_counter.num_models_seen > seen_after_step0
    torch.testing.assert_close(vid_s2, vid_e2, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(aud_s2, aud_e2, rtol=1e-4, atol=1e-4)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("mode", ["FULL", "PIECEWISE"])
def test_cuda_recaptures_after_conditioning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    if not current_omni_platform.is_cuda() or not current_omni_platform.is_available():
        pytest.skip("requires CUDA")
    _require_magi_compiler()
    from magi_compiler.magi_backend.cuda_graph_mgr import cuda_graph_mgr

    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    device = torch.device("cuda", 0)
    pipe = object.__new__(Magi2Pipeline)
    nn.Module.__init__(pipe)
    pipe.device_str = str(device)
    pipe._is_output_rank = True
    pipe._transformer_is_layerwise_offloaded = False
    pipe._text_encoder_tp = 1
    pipe.transformer = _tiny_magi_model(seed=131, params_dtype=torch.bfloat16).to(device)
    sampler = _tiny_magi_sampler(pipe.transformer)
    step = sampler.prepare_model_input(
        **_sample_inputs(0, txt_tokens=24, device=device, dtype=torch.bfloat16),
        t=torch.tensor([900.0]),
        cfg_config=CFGConfig(),
    )
    with torch.inference_mode():
        expected = [value.clone() for value in sampler.forward(step)]

    torch._dynamo.reset()
    settings = Magi2CompilerSettings(backend="magi", cudagraph_mode=mode, cache_root_dir=str(tmp_path))
    assert maybe_compile_magi2_transformer(
        pipe.transformer, settings=settings, options={"emulate_precision_casts": True}
    )
    global_count = cuda_graph_mgr().graph_count

    def check_capture_and_replay() -> None:
        for _ in range(2):
            for actual, target in zip(sampler.forward(step), expected, strict=True):
                torch.testing.assert_close(actual, target, rtol=2e-2, atol=2e-2)
        assert pipe.transformer.block._magi2_graph_manager.graph_count > 0
        assert cuda_graph_mgr().graph_count == global_count

    with torch.inference_mode():
        check_capture_and_replay()
        with pipe._conditioning_memory_window():
            assert not hasattr(pipe.transformer.block, "_magi2_graph_manager")
            assert next(pipe.transformer.block.parameters()).device.type == "cpu"
        check_capture_and_replay()


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_boundary_custom_ops_and_split_free_layers_without_magi_compiler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _require_musa_device()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")

    gen = torch.Generator(device="cpu").manual_seed(107)
    modality_mapping = torch.tensor([2, 0, 1, 0, 2, 1], dtype=torch.int64, device=device)
    full_disp = ModalityDispatcher(modality_mapping, 3)
    permuted_x = torch.randn(6, 32, generator=gen, dtype=torch.bfloat16).to(device)
    light_without_perm = LightweightModalityDispatcher(
        full_disp.permute_mapping,
        full_disp.inv_permute_mapping,
        full_disp.group_size_cpu,
        full_disp.num_modalities,
        permuted_modality_mapping=None,
    )

    norm = MultiModalityRMSNorm(32, num_modality=3).to(device)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(norm.weight.shape, generator=gen, dtype=torch.float32).to(device) * 0.1)
    torch.testing.assert_close(norm(permuted_x, full_disp), norm(permuted_x, light_without_perm), rtol=0.0, atol=0.0)

    grouped = Magi2GroupedLinear(32, 24, num_experts=3, bias=True, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        grouped.weight.copy_(torch.randn(grouped.weight.shape, generator=gen, dtype=torch.bfloat16).to(device) * 0.1)
        assert grouped.bias is not None
        grouped.bias.copy_(torch.randn(grouped.bias.shape, generator=gen, dtype=torch.bfloat16).to(device) * 0.1)
    torch.testing.assert_close(
        grouped(permuted_x, full_disp),
        grouped(permuted_x, light_without_perm),
        rtol=1e-2,
        atol=1e-2,
    )

    ref_model = _tiny_magi_model(seed=119, params_dtype=torch.bfloat16).to(device)
    bounded_model = _tiny_magi_model(seed=119, params_dtype=torch.bfloat16).to(device)
    for layer in bounded_model.block.layers:
        install_layer_boundary_ops(layer, pass_moe_weights=False)

    ref_sampler = _tiny_magi_sampler(ref_model)
    bounded_sampler = _tiny_magi_sampler(bounded_model)

    step_ref = ref_sampler.prepare_model_input(
        **_sample_inputs(13, txt_tokens=4, device=device, dtype=torch.bfloat16),
        t=torch.tensor([900.0]),
        cfg_config=CFGConfig(),
    )
    step_bounded = bounded_sampler.prepare_model_input(
        **_sample_inputs(13, txt_tokens=4, device=device, dtype=torch.bfloat16),
        t=torch.tensor([900.0]),
        cfg_config=CFGConfig(),
    )
    packed = bounded_sampler.data_proxy.process_input(step_bounded)
    with torch.inference_mode():
        ref_out = ref_sampler.forward(step_ref)
        unbound_out = bounded_sampler.forward(step_bounded)
        with bind_block_exec_context(packed.model_args[3], [packed.model_args[0].shape[0]]):
            bound_out = bounded_sampler.forward(step_bounded)

    assert ref_out[0].device == device and ref_out[1].device == device
    torch.testing.assert_close(unbound_out[0], ref_out[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(unbound_out[1], ref_out[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(bound_out[0], ref_out[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(bound_out[1], ref_out[1], rtol=0.0, atol=0.0)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_magi_regional_compilation_matches_eager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _require_musa_device()
    _require_magi_compiler()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")

    eager_model = _tiny_magi_model(seed=123, params_dtype=torch.bfloat16).to(device)
    compiled_model = _tiny_magi_model(seed=123, params_dtype=torch.bfloat16).to(device)
    eager_sampler = _tiny_magi_sampler(eager_model)
    compiled_sampler = _tiny_magi_sampler(compiled_model)

    steps_eager = [
        eager_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4, device=device, dtype=torch.bfloat16),
            t=torch.tensor([900.0]),
            cfg_config=CFGConfig(),
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=7, device=device, dtype=torch.bfloat16),
            t=torch.tensor([450.0]),
            cfg_config=CFGConfig(),
        ),
    ]
    steps_comp = [
        compiled_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4, device=device, dtype=torch.bfloat16),
            t=torch.tensor([900.0]),
            cfg_config=CFGConfig(),
        ),
        compiled_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=7, device=device, dtype=torch.bfloat16),
            t=torch.tensor([450.0]),
            cfg_config=CFGConfig(),
        ),
    ]

    magi_settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode="NONE",
        aot=False,
        cache_root_dir=str(tmp_path / "musa_magi_regional_cache"),
    )
    torch._dynamo.reset()
    assert maybe_compile_magi2_transformer(
        compiled_model,
        settings=magi_settings,
        dynamic=True,
        options={"emulate_precision_casts": True},
    )

    with torch.inference_mode():
        expected = [eager_sampler.forward(step) for step in steps_eager]
        actual = [compiled_sampler.forward(step) for step in steps_comp]

    for (vid_act, aud_act), (vid_exp, aud_exp) in zip(actual, expected, strict=True):
        assert vid_act.device == device and aud_act.device == device
        torch.testing.assert_close(vid_act, vid_exp, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(aud_act, aud_exp, rtol=2e-2, atol=2e-2)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
@pytest.mark.parametrize("cudagraph_mode", ["PIECEWISE", "FULL"])
def test_musa_whole_block_cudagraph_modes_match_eager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cudagraph_mode: str,
) -> None:
    device = _require_musa_device()
    _require_magi_compiler()
    from magi_compiler.utils import compilation_counter

    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    dynamic = cudagraph_mode == "PIECEWISE"

    eager_model = _tiny_magi_model(seed=131, params_dtype=torch.bfloat16).to(device)
    compiled_model = _tiny_magi_model(seed=131, params_dtype=torch.bfloat16).to(device)
    eager_sampler = _tiny_magi_sampler(eager_model)
    compiled_sampler = _tiny_magi_sampler(compiled_model)

    second_txt_tokens = 28 if dynamic else 24
    steps_eager = [
        eager_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=24, device=device, dtype=torch.bfloat16),
            t=torch.tensor([900.0]),
            cfg_config=CFGConfig(),
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=second_txt_tokens, device=device, dtype=torch.bfloat16),
            t=torch.tensor([450.0]),
            cfg_config=CFGConfig(),
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(2, txt_tokens=second_txt_tokens, device=device, dtype=torch.bfloat16),
            t=torch.tensor([250.0]),
            cfg_config=CFGConfig(),
        ),
    ]
    steps_comp = [
        compiled_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=24, device=device, dtype=torch.bfloat16),
            t=torch.tensor([900.0]),
            cfg_config=CFGConfig(),
        ),
        compiled_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=second_txt_tokens, device=device, dtype=torch.bfloat16),
            t=torch.tensor([450.0]),
            cfg_config=CFGConfig(),
        ),
        compiled_sampler.prepare_model_input(
            **_sample_inputs(2, txt_tokens=second_txt_tokens, device=device, dtype=torch.bfloat16),
            t=torch.tensor([250.0]),
            cfg_config=CFGConfig(),
        ),
    ]

    settings = Magi2CompilerSettings(
        backend="magi",
        cudagraph_mode=cudagraph_mode,  # type: ignore[arg-type]
        aot=False,
        cache_root_dir=str(tmp_path / f"musa_whole_block_{cudagraph_mode.lower()}_cache"),
    )
    torch._dynamo.reset()
    assert maybe_compile_magi2_transformer(
        compiled_model,
        settings=settings,
        dynamic=dynamic,
        options={"emulate_precision_casts": True},
    )
    assert getattr(compiled_model.block, "_magi2_whole_block", None) is not None

    with torch.inference_mode():
        expected = [eager_sampler.forward(step) for step in steps_eager]
        first = compiled_sampler.forward(steps_comp[0])
        second = compiled_sampler.forward(steps_comp[1])
        seen_after_warmup = compilation_counter.num_piecewise_graphs_seen
        third = compiled_sampler.forward(steps_comp[2])
        actual = [first, second, third]

    assert compilation_counter.num_piecewise_graphs_seen == seen_after_warmup
    for (vid_act, aud_act), (vid_exp, aud_exp) in zip(actual, expected, strict=True):
        assert vid_act.device == device and aud_act.device == device
        torch.testing.assert_close(vid_act, vid_exp, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(aud_act, aud_exp, rtol=2e-2, atol=2e-2)


@hardware_test(res={"musa": "S5000"}, num_cards=1)
def test_musa_cpu_offload_streams_block_weights_and_matches_eager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _require_musa_device()
    _require_magi_compiler()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")

    eager_model = _tiny_magi_model(seed=149, params_dtype=torch.bfloat16).to(device)
    with torch.device("cpu"):
        offload_model = _tiny_magi_model(seed=149, params_dtype=torch.bfloat16)
    offload_model.pre_adapter.to(device)
    offload_model.post_adapter.to(device)
    install_magi2_preload_cpu_guard(offload_model)
    offload_model.to(device)
    assert all(param.device.type == "cpu" for param in offload_model.block.parameters())

    settings = Magi2CompilerSettings(
        backend="magi",
        cpu_offload=True,
        resident_ratio=0.5,
        offload_policy="COST_EFFECTIVE",
        keep_on_device_mib=0,
        aot=False,
        cache_root_dir=str(tmp_path / "musa_cpu_offload_cache"),
    )
    torch._dynamo.reset()
    assert maybe_compile_magi2_transformer(
        offload_model,
        settings=settings,
        target_device=device,
        options={"emulate_precision_casts": True},
    )
    assert getattr(offload_model.block, "_magi_offloaded_once", False) is True
    assert next(offload_model.pre_adapter.parameters()).device == device
    assert next(offload_model.post_adapter.parameters()).device == device
    assert all(param.device.type == "cpu" for param in offload_model.block.parameters())

    eager_sampler = _tiny_magi_sampler(eager_model)
    offload_sampler = _tiny_magi_sampler(offload_model)

    steps_eager = [
        eager_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4, device=device, dtype=torch.bfloat16),
            t=torch.tensor([900.0]),
            cfg_config=CFGConfig(),
        ),
        eager_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=6, device=device, dtype=torch.bfloat16),
            t=torch.tensor([450.0]),
            cfg_config=CFGConfig(),
        ),
    ]
    steps_offload = [
        offload_sampler.prepare_model_input(
            **_sample_inputs(0, txt_tokens=4, device=device, dtype=torch.bfloat16),
            t=torch.tensor([900.0]),
            cfg_config=CFGConfig(),
        ),
        offload_sampler.prepare_model_input(
            **_sample_inputs(1, txt_tokens=6, device=device, dtype=torch.bfloat16),
            t=torch.tensor([450.0]),
            cfg_config=CFGConfig(),
        ),
    ]

    with torch.inference_mode():
        expected = [eager_sampler.forward(step) for step in steps_eager]
        actual = [offload_sampler.forward(step) for step in steps_offload]

    assert all(param.device.type == "cpu" for param in offload_model.block.parameters())
    for (vid_act, aud_act), (vid_exp, aud_exp) in zip(actual, expected, strict=True):
        assert vid_act.device == device and aud_act.device == device
        torch.testing.assert_close(vid_act, vid_exp, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(aud_act, aud_exp, rtol=2e-2, atol=2e-2)
