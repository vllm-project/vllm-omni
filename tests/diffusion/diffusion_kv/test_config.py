# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.config.omni_config import _DiffusionConfigProjection
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _fixed_master_port(monkeypatch) -> None:
    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda _self: 29500)


def test_dense_legacy_is_default() -> None:
    config = OmniDiffusionConfig.from_kwargs()

    assert config.diffusion_kv_mode is DiffusionKVCacheMode.DENSE_LEGACY


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize("mode", [None, "dense_legacy", DiffusionKVCacheMode.DENSE_LEGACY])
def test_prefix_caching_rejects_non_paged_mode(config_cls, mode) -> None:
    kwargs = {} if mode is None else {"diffusion_kv_mode": mode}
    with pytest.raises(
        ValueError,
        match="set diffusion_kv_mode='paged_scheduler' or disable enable_prefix_caching",
    ):
        config_cls.from_kwargs(enable_prefix_caching=True, **kwargs)


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
def test_prefix_caching_accepts_paged_scheduler(config_cls) -> None:
    config = config_cls.from_kwargs(
        diffusion_kv_mode="paged_scheduler",
        diffusion_kv_max_rows_per_request=2,
        enable_prefix_caching=True,
    )

    assert config.enable_prefix_caching is True
    assert config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER


@pytest.mark.parametrize("build_config", [OmniDiffusionConfig, OmniDiffusionConfig.from_kwargs])
def test_prefix_caching_rejects_sleep_mode(build_config) -> None:
    with pytest.raises(ValueError, match="disable enable_prefix_caching or enable_sleep_mode"):
        build_config(
            diffusion_kv_mode="paged_scheduler",
            diffusion_kv_max_rows_per_request=2,
            enable_prefix_caching=True,
            enable_sleep_mode=True,
        )


@pytest.mark.parametrize("mode", ["dense_legacy", "paged_scheduler"])
def test_sleep_mode_accepts_disabled_prefix_caching(mode) -> None:
    config = OmniDiffusionConfig.from_kwargs(
        diffusion_kv_mode=mode,
        diffusion_kv_max_rows_per_request=2,
        enable_prefix_caching=False,
        enable_sleep_mode=True,
    )

    assert config.enable_sleep_mode is True
    assert config.enable_prefix_caching is False


@pytest.mark.parametrize(
    "build_config",
    [OmniDiffusionConfig, OmniDiffusionConfig.from_kwargs, _DiffusionConfigProjection.from_kwargs],
)
def test_prefix_caching_rejects_weight_transfer(build_config) -> None:
    with pytest.raises(ValueError, match="disable enable_prefix_caching or weight_transfer_config"):
        build_config(
            diffusion_kv_mode="paged_scheduler",
            diffusion_kv_max_rows_per_request=2,
            enable_prefix_caching=True,
            weight_transfer_config={"backend": "ipc"},
        )


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize("mode", ["dense_legacy", "paged_scheduler"])
def test_weight_transfer_accepts_disabled_prefix_caching(config_cls, mode) -> None:
    config = config_cls.from_kwargs(
        diffusion_kv_mode=mode,
        diffusion_kv_max_rows_per_request=2,
        enable_prefix_caching=False,
        weight_transfer_config={"backend": "ipc"},
    )

    assert config.weight_transfer_config == {"backend": "ipc"}
    assert config.enable_prefix_caching is False


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_native_kv_transfer_requires_prefix_caching_disabled(enable_prefix_caching) -> None:
    kwargs = dict(
        diffusion_kv_mode="paged_scheduler",
        diffusion_kv_max_rows_per_request=2,
        enable_prefix_caching=enable_prefix_caching,
        kv_transfer_config={
            "kv_connector": "MooncakeConnector",
            "kv_role": "kv_consumer",
            "engine_id": "test-diffusion",
        },
    )
    if enable_prefix_caching:
        with pytest.raises(ValueError, match="disable enable_prefix_caching for AR KV import"):
            OmniDiffusionConfig.from_kwargs(**kwargs)
    else:
        config = OmniDiffusionConfig.from_kwargs(**kwargs)
        assert config.kv_transfer_config.kv_role == "kv_consumer"


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize("mode", ["dense_legacy", "paged_scheduler"])
def test_disabled_prefix_caching_accepts_both_modes(config_cls, mode) -> None:
    config = config_cls.from_kwargs(
        diffusion_kv_mode=mode,
        diffusion_kv_max_rows_per_request=2,
        enable_prefix_caching=False,
    )

    assert config.enable_prefix_caching is False
    assert config.diffusion_kv_mode.value == mode


def test_paged_worker_local_is_rejected_until_implemented() -> None:
    with pytest.raises(ValueError, match="reserved but not implemented"):
        OmniDiffusionConfig.from_kwargs(diffusion_kv_mode="paged_worker_local")


def test_unknown_cache_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported Diffusion KV diffusion_kv_mode"):
        OmniDiffusionConfig.from_kwargs(diffusion_kv_mode="unknown")


def test_non_mapping_omni_kv_config_is_rejected() -> None:
    with pytest.raises(TypeError, match="omni_kv_config must be a mapping"):
        OmniDiffusionConfig.from_kwargs(omni_kv_config="paged_scheduler")


def test_paged_scheduler_rejects_dense_connector_kv_receive() -> None:
    with pytest.raises(ValueError, match="does not support imported AR KV"):
        OmniDiffusionConfig.from_kwargs(
            diffusion_kv_mode="paged_scheduler",
            diffusion_kv_max_rows_per_request=1,
            max_num_batched_tokens=1,
            omni_kv_config={"need_recv_cache": True},
        )


def test_paged_scheduler_does_not_depend_on_model_registry() -> None:
    config = OmniDiffusionConfig.from_kwargs(
        model_class_name="FutureDiffusionModel",
        diffusion_kv_mode="paged_scheduler",
        diffusion_kv_max_rows_per_request=1,
        max_num_batched_tokens=1,
    )

    assert config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
def test_paged_scheduler_mode_is_platform_agnostic(config_cls) -> None:
    config = config_cls.from_kwargs(
        diffusion_kv_mode="paged_scheduler",
        diffusion_kv_max_rows_per_request=1,
    )

    assert config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER


def test_paged_scheduler_requires_a_worker_row_limit() -> None:
    with pytest.raises(ValueError, match="requires diffusion_kv_max_rows_per_request"):
        OmniDiffusionConfig.from_kwargs(diffusion_kv_mode="paged_scheduler")
    with pytest.raises(ValueError, match="requires diffusion_kv_max_rows_per_request"):
        _DiffusionConfigProjection.from_kwargs(diffusion_kv_mode="paged_scheduler")


@pytest.mark.parametrize("invalid_limit", [0, -1, True, 1.5])
def test_worker_row_limit_must_be_a_positive_integer(invalid_limit: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        OmniDiffusionConfig.from_kwargs(diffusion_kv_max_rows_per_request=invalid_limit)
    with pytest.raises((TypeError, ValueError)):
        _DiffusionConfigProjection.from_kwargs(diffusion_kv_max_rows_per_request=invalid_limit)


@pytest.mark.parametrize("dtype", ["fp8", "fp8_e4m3"])
def test_dense_legacy_allows_attention_quantization(dtype) -> None:
    config = OmniDiffusionConfig.from_kwargs(diffusion_kv_cache_dtype=dtype)
    assert config.diffusion_kv_mode is DiffusionKVCacheMode.DENSE_LEGACY


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize(
    "spec",
    [
        {"backend": "TRTLLM_ATTN", "quant": {"dtype_qk": "int8"}},
        {"backend": "FLASH_ATTN", "quant": {"precision": "fp8"}},
    ],
)
def test_unified_knob_conflicts_with_explicit_quant_spec(config_cls, spec) -> None:
    with pytest.raises(ValueError, match="conflicts with a diffusion_attention_config quant spec"):
        config_cls.from_kwargs(
            diffusion_kv_cache_dtype="fp8",
            diffusion_attention_config={"default": spec},
        )


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
def test_unified_knob_allows_backend_pin_without_dtypes(config_cls) -> None:
    config = config_cls.from_kwargs(
        diffusion_kv_cache_dtype="fp8",
        diffusion_attention_config={"default": {"backend": "TRTLLM_ATTN", "quant": {"flashinfer_backend": "fa2"}}},
    )
    assert config.diffusion_kv_cache_dtype == "fp8"


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize(
    "dtype, quant",
    [
        ("fp8", {"fp8_fa_mode": "C8V16_TILING512"}),
        ("mxfp4", {"mxfp4_scale_alg": 0, "mxfp4_dst_type_max": 6.0}),
    ],
)
@pytest.mark.parametrize("per_role", [False, True])
@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("explicit_precision", [False, True])
def test_mindie_execution_options_match_resolved_precision(
    config_cls, dtype, quant, per_role, scheduled, explicit_precision
) -> None:
    """Both precision selectors accept matching options before applying skip rules."""
    quant = {**quant, **({"precision": dtype} if explicit_precision else {})}
    spec = {"backend": "FLASH_ATTN", "quant": quant}
    attention_config: dict[str, object] = {"per_role": {"self": spec}} if per_role else {"default": spec}
    config_kwargs: dict[str, object] = (
        {"diffusion_attention_schedule": {"profiles": {"quantized": attention_config}}}
        if scheduled
        else {"diffusion_attention_config": attention_config}
    )
    config = config_cls.from_kwargs(
        diffusion_kv_cache_dtype=None if explicit_precision else dtype,
        diffusion_kv_cache_skip_steps="0-1",
        diffusion_kv_cache_skip_layers="0",
        **config_kwargs,
    )
    assert config.diffusion_kv_cache_dtype == (None if explicit_precision else dtype)
    assert config.diffusion_kv_cache_skip_step_indices == {0, 1}
    assert config.diffusion_kv_cache_skip_layer_indices == {0}
    configured = (
        config.diffusion_attention_schedule.profiles["quantized"] if scheduled else config.diffusion_attention_config
    )
    resolved, _ = configured.resolve_with_source("self")
    assert resolved.backend_kwargs() == {"quant": quant}


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize(
    "precision, option, value, required_precision",
    [
        ("mxfp8", "fp8_fa_mode", "C8V16_TILING512", "fp8"),
        ("mxfp4", "fp8_fa_mode", "HIGH_PRECISION", "fp8"),
        ("fp8", "mxfp4_scale_alg", 0, "mxfp4"),
        ("mxfp8", "mxfp4_dst_type_max", 0.0, "mxfp4"),
    ],
)
@pytest.mark.parametrize("per_role", [False, True])
@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("explicit_precision", [False, True])
def test_mindie_execution_options_reject_mismatched_precision(
    config_cls, precision, option, value, required_precision, per_role, scheduled, explicit_precision
) -> None:
    """Reject ignored execution options through both public configuration constructors."""
    quant = {option: value, **({"precision": precision} if explicit_precision else {})}
    spec = {"backend": "FLASH_ATTN", "quant": quant}
    attention_config: dict[str, object] = {"per_role": {"self": spec}} if per_role else {"default": spec}
    config_kwargs: dict[str, object] = (
        {"diffusion_attention_schedule": {"profiles": {"quantized": attention_config}}}
        if scheduled
        else {"diffusion_attention_config": attention_config}
    )
    with pytest.raises(ValueError, match=f"quant.{option} requires precision '{required_precision}'") as exc:
        config_cls.from_kwargs(
            diffusion_kv_cache_dtype=None if explicit_precision else precision,
            **config_kwargs,
        )
    assert f"resolved precision is {precision!r}" in str(exc.value)
    assert ("profile 'quantized'" if scheduled else "diffusion_attention_config") in str(exc.value)


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize("dtype", [None, "auto", "float"])
@pytest.mark.parametrize(
    "option, value",
    [("fp8_fa_mode", "C8V16_TILING512"), ("mxfp4_scale_alg", 0), ("mxfp4_dst_type_max", 0.0)],
)
def test_mindie_execution_options_require_selected_precision(config_cls, dtype, option, value) -> None:
    """An execution option cannot silently leave attention in native precision."""
    with pytest.raises(ValueError, match=f"quant.{option} requires precision"):
        config_cls.from_kwargs(
            diffusion_kv_cache_dtype=dtype,
            diffusion_attention_config={"default": {"backend": "FLASH_ATTN", "quant": {option: value}}},
        )


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
def test_mindie_schedule_options_do_not_inherit_baseline_precision(config_cls) -> None:
    """A profile needs its own precision selector or the global dtype."""
    with pytest.raises(ValueError, match="profile 'quantized'.*resolved precision is None"):
        config_cls.from_kwargs(
            diffusion_attention_config={"default": {"backend": "FLASH_ATTN", "quant": {"precision": "fp8"}}},
            diffusion_attention_schedule={
                "profiles": {
                    "quantized": {"default": {"backend": "FLASH_ATTN", "quant": {"fp8_fa_mode": "C8V16_TILING512"}}}
                }
            },
        )


@pytest.mark.parametrize("config_cls", [OmniDiffusionConfig, _DiffusionConfigProjection])
@pytest.mark.parametrize(
    "spec",
    [
        {"backend": "TRTLLM_ATTN", "quant": {"dtype_qk": "int8"}},
        {"backend": "FLASH_ATTN", "quant": {"precision": "fp8", "fp8_fa_mode": "C8V16_TILING512"}},
        {"backend": "FLASH_ATTN", "quant": {"precision": "mxfp8"}},
        {"backend": "FLASH_ATTN", "quant": {"precision": "mxfp4", "mxfp4_scale_alg": 0}},
    ],
)
def test_explicit_quant_spec_without_knob_is_allowed(config_cls, spec) -> None:
    config = config_cls.from_kwargs(
        diffusion_attention_config={"default": spec},
    )
    assert config.diffusion_kv_cache_dtype is None
    backend_kwargs = config.diffusion_attention_config.default.backend_kwargs()
    assert backend_kwargs["quant"].items() >= spec["quant"].items()
