# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests that parallel_config survives the create_default_diffusion roundtrip.

Regression tests for https://github.com/vllm-project/vllm-omni/issues/1862
"""

import json
from collections.abc import Mapping

import pytest
import torch

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import extract_diffusion_stage_config_kwargs
from vllm_omni.diffusion.data import (
    DiffusionParallelConfig,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.model_metadata import (
    FLUX2_KLEIN_MAX_INPUT_IMAGES,
    HUNYUAN_IMAGE3_MAX_INPUT_IMAGES,
    QWEN_IMAGE_EDIT_PLUS_MAX_INPUT_IMAGES,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _local_model_paths(monkeypatch):
    # These tests exercise config transport, not model repository resolution.
    monkeypatch.setattr("vllm_omni.diffusion.data.get_model_path", lambda model, revision: model)


def _roundtrip_diffusion_config(**kwargs) -> OmniDiffusionConfig:
    """Simulate the real path: create_default_diffusion → OmniDiffusionConfig.

    Does NOT manually reconstruct parallel_config — relies on
    OmniDiffusionConfig.__post_init__ to handle the dict, just like
    the production code path does.
    """
    stages = StageConfigFactory.create_default_diffusion(kwargs)
    engine_args = dict(stages[0]["engine_args"])
    diffusion_kwargs = extract_diffusion_stage_config_kwargs(engine_args, stage_id=0)
    return OmniDiffusionConfig(**{name: value for name, value in diffusion_kwargs.items() if value is not None})


def test_direct_config_extras_are_independent_dicts():
    first = OmniDiffusionConfig(model="test-model")
    second = OmniDiffusionConfig(model="test-model")

    assert first.extras.get("prefix_kv_cache_dtype") is None
    first.extras["prefix_kv_cache_dtype"] = "fp8"
    assert second.extras == {}


def test_direct_config_preserves_explicit_extras():
    config = OmniDiffusionConfig(model="test-model", extras={"prefix_kv_cache_dtype": "fp8"})

    assert config.extras["prefix_kv_cache_dtype"] == "fp8"


class TestParallelConfigPropagation:
    """Core regression tests: parallel_config must survive serialization."""

    def test_tp2_roundtrip(self):
        pc = DiffusionParallelConfig(tensor_parallel_size=2)
        od = _roundtrip_diffusion_config(model="test-model", parallel_config=pc)
        assert od.parallel_config.tensor_parallel_size == 2
        assert od.parallel_config.world_size == 2

    def test_tp4_devices_and_config(self):
        pc = DiffusionParallelConfig(tensor_parallel_size=4)
        stages = StageConfigFactory.create_default_diffusion({"parallel_config": pc, "model": "x"})
        assert stages[0]["runtime"]["devices"] == "0,1,2,3"

        od = _roundtrip_diffusion_config(parallel_config=pc, model="x")
        assert od.parallel_config.tensor_parallel_size == 4
        assert od.parallel_config.world_size == 4

    def test_sp_config_roundtrip(self):
        pc = DiffusionParallelConfig(
            tensor_parallel_size=2,
            ulysses_degree=2,
            ring_degree=1,
            ulysses_a2a_backend="copy_engine",
        )
        od = _roundtrip_diffusion_config(model="x", parallel_config=pc)
        assert od.parallel_config.ulysses_degree == 2
        assert od.parallel_config.ring_degree == 1
        assert od.parallel_config.ulysses_a2a_backend == "copy_engine"

    def test_ulysses_ce_overlap_roundtrip(self):
        pc = DiffusionParallelConfig(ulysses_degree=2, ulysses_a2a_backend="copy_engine", ulysses_overlap_chunks=4)
        od = _roundtrip_diffusion_config(model="x", parallel_config=pc)
        assert od.parallel_config.ulysses_overlap_chunks == 4
        assert od.parallel_config.ulysses_a2a_backend == "copy_engine"

    @pytest.mark.parametrize(
        "overrides",
        [
            {"ulysses_overlap_chunks": -1},
            {"ulysses_mode": "advanced_uaa"},
            {"ring_degree": 2},
            {"ulysses_a2a_backend": "nccl"},
        ],
    )
    def test_ulysses_ce_overlap_rejects_invalid_config(self, overrides, monkeypatch):
        from vllm_omni.platforms import current_omni_platform

        # The nccl rule is the CUDA rule; NPU allows the default transport (covered separately).
        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
        values = dict(ulysses_degree=2, ulysses_a2a_backend="copy_engine", ulysses_overlap_chunks=2)
        values.update(overrides)
        with pytest.raises(ValueError, match="ulysses_overlap_chunks"):
            DiffusionParallelConfig(**values)

    def test_ulysses_ce_overlap_allows_default_transport_on_npu(self, monkeypatch):
        from vllm_omni.platforms import current_omni_platform

        monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
        config = DiffusionParallelConfig(ulysses_degree=2, ulysses_a2a_backend="nccl", ulysses_overlap_chunks=2)
        assert config.ulysses_overlap_chunks == 2

    def test_unknown_a2a_backend_raises_value_error(self):
        with pytest.raises(ValueError, match="ulysses_a2a_backend must be one of"):
            DiffusionParallelConfig(ulysses_a2a_backend="flashinfer")

    def test_mask_sp_padding_roundtrip(self):
        pc = DiffusionParallelConfig(ulysses_degree=2, mask_sp_padding=True)
        od = _roundtrip_diffusion_config(model="x", parallel_config=pc)
        assert od.parallel_config.mask_sp_padding is True

    def test_mask_sp_padding_defaults_false(self):
        pc = DiffusionParallelConfig(ulysses_degree=2)
        od = _roundtrip_diffusion_config(model="x", parallel_config=pc)
        assert od.parallel_config.mask_sp_padding is False

    def test_cfg_parallel_roundtrip(self):
        pc = DiffusionParallelConfig(cfg_parallel_size=2)
        od = _roundtrip_diffusion_config(model="x", parallel_config=pc)
        assert od.parallel_config.cfg_parallel_size == 2
        assert od.parallel_config.world_size == 2

    def test_no_parallel_config_defaults_to_tp1(self):
        od = _roundtrip_diffusion_config(model="x")
        assert od.parallel_config.tensor_parallel_size == 1
        assert od.parallel_config.world_size == 1

    def test_num_gpus_derived_from_world_size(self):
        pc = DiffusionParallelConfig(tensor_parallel_size=2)
        od = _roundtrip_diffusion_config(model="x", parallel_config=pc)
        assert od.num_gpus == 2

    def test_dp_is_inferred_from_num_gpus(self):
        pc = DiffusionParallelConfig(tensor_parallel_size=2, ulysses_degree=2)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=8)
        assert od.parallel_config.data_parallel_size == 2
        assert od.parallel_config.world_size == 8

    def test_explicit_dp_is_validated_against_num_gpus(self):
        pc = DiffusionParallelConfig(tensor_parallel_size=2, data_parallel_size=2)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4)
        assert od.parallel_config.data_parallel_size == 2

        with pytest.raises(ValueError, match="does not match WORLD-derived value"):
            OmniDiffusionConfig.from_kwargs(
                model="x",
                parallel_config=DiffusionParallelConfig(tensor_parallel_size=2, data_parallel_size=2),
                num_gpus=8,
            )

    def test_hsdp_does_not_infer_ordinary_dp(self):
        pc = DiffusionParallelConfig(use_hsdp=True, hsdp_shard_size=4)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4)
        assert od.parallel_config.data_parallel_size == 1
        assert od.parallel_config.world_size == 4

    def test_hsdp_data_parallel_exposes_world_as_request_lanes(self):
        pc = DiffusionParallelConfig(
            use_hsdp=True,
            hsdp_data_parallel=True,
            hsdp_shard_size=4,
        )
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4)

        assert od.parallel_config.data_parallel_size == 4
        assert od.parallel_config.world_size == 4

    @pytest.mark.parametrize(
        "cache_backend, enabled",
        [
            ("tea_cache", None),
            ("cache_dit", None),
            ("mag_cache", None),
            ("step_cache", None),
            ("inter_request", None),
            ("inter_request+cache_dit", None),
            ("none", True),
            ("cache_dit", True),
        ],
    )
    def test_hsdp_data_parallel_rejects_rank_local_cache_backends(self, cache_backend, enabled):
        pc = DiffusionParallelConfig(use_hsdp=True, hsdp_data_parallel=True, hsdp_shard_size=4)

        with pytest.raises(ValueError, match="cannot be combined with hsdp_data_parallel"):
            OmniDiffusionConfig.from_kwargs(
                model="x",
                parallel_config=pc,
                num_gpus=4,
                cache_backend=cache_backend,
                enable_inter_request_cache=enabled,
            )

    @pytest.mark.parametrize("cache_backend", ["none", "sea_cache"])
    def test_hsdp_data_parallel_allows_synchronized_cache_backends(self, cache_backend):
        pc = DiffusionParallelConfig(use_hsdp=True, hsdp_data_parallel=True, hsdp_shard_size=4)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4, cache_backend=cache_backend)

        assert od.cache_backend == cache_backend

    def test_hsdp_data_parallel_defaults_request_batch_wait(self):
        pc = DiffusionParallelConfig(use_hsdp=True, hsdp_data_parallel=True, hsdp_shard_size=4)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4)

        assert od.request_batch_max_wait_ms == 500.0

    def test_hsdp_data_parallel_keeps_explicit_zero_request_batch_wait(self):
        pc = DiffusionParallelConfig(use_hsdp=True, hsdp_data_parallel=True, hsdp_shard_size=4)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4, request_batch_max_wait_ms=0)

        assert od.request_batch_max_wait_ms == 0.0

    def test_hsdp_without_data_parallel_disables_request_batch_wait_by_default(self):
        pc = DiffusionParallelConfig(use_hsdp=True, hsdp_shard_size=4)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4)

        assert od.request_batch_max_wait_ms == 0.0

    def test_hsdp_without_data_parallel_keeps_cache_backends(self):
        pc = DiffusionParallelConfig(use_hsdp=True, hsdp_shard_size=4)
        od = OmniDiffusionConfig.from_kwargs(model="x", parallel_config=pc, num_gpus=4, cache_backend="tea_cache")

        assert od.cache_backend == "tea_cache"


class TestInterRequestCacheSwitch:
    @pytest.mark.parametrize(
        "backend, enabled, expected",
        [
            (None, True, "inter_request"),
            ("cache_dit", True, "inter_request+cache_dit"),
            ("tea_cache", False, "tea_cache"),
            ("inter_request", True, "inter_request"),
            ("inter_request+cache_dit", None, "inter_request+cache_dit"),
            ("cache_dit+inter_request", None, "cache_dit+inter_request"),
        ],
    )
    def test_direct_config(self, backend, enabled, expected):
        config = OmniDiffusionConfig(model="x", cache_backend=backend, enable_inter_request_cache=enabled)
        assert config.cache_backend == expected

    @pytest.mark.parametrize(
        "backend, enabled",
        [
            ("inter_request", False),
            ("inter_request+cache_dit", False),
            ("cache_dit+inter_request", False),
            ("tea_cache", True),
            ("sea_cache", True),
        ],
    )
    def test_rejects_conflicting_backends(self, backend, enabled):
        with pytest.raises(ValueError, match=f"enable_inter_request_cache={enabled}.*cache_backend"):
            _roundtrip_diffusion_config(model="x", cache_backend=backend, enable_inter_request_cache=enabled)


class TestCreateDefaultDiffusion:
    """Verify engine_args structure from create_default_diffusion."""

    def test_parallel_config_serialized_as_dict(self):
        """The key fix: parallel_config must appear in engine_args as a dict."""
        pc = DiffusionParallelConfig(tensor_parallel_size=2)
        stages = StageConfigFactory.create_default_diffusion({"model": "x", "parallel_config": pc})
        ea = stages[0]["engine_args"]
        assert "parallel_config" in ea
        assert isinstance(ea["parallel_config"], Mapping)
        assert ea["parallel_config"]["tensor_parallel_size"] == 2

    def test_dtype_serialized_as_string(self):
        stages = StageConfigFactory.create_default_diffusion({"dtype": torch.float16, "model": "x"})
        assert stages[0]["engine_args"]["dtype"] == "float16"

    def test_cache_backend_defaults_to_none(self):
        stages = StageConfigFactory.create_default_diffusion({"model": "x"})
        assert stages[0]["engine_args"]["cache_backend"] == "none"

    def test_explicit_none_cache_backend_canonicalizes_to_none(self):
        """Regression for #7032: ``cache_backend=None`` (e.g. an example CLI default)
        must reach the pipeline as the canonical ``"none"`` string."""
        od = _roundtrip_diffusion_config(model="x", cache_backend=None)
        assert od.cache_backend == "none"

        od = OmniDiffusionConfig.from_kwargs(model="x", cache_backend=None)
        assert od.cache_backend == "none"

    def test_single_gpu_default_devices(self):
        stages = StageConfigFactory.create_default_diffusion({"model": "x"})
        assert stages[0]["runtime"]["devices"] == "0"

    def test_extra_kwargs_forwarded(self):
        stages = StageConfigFactory.create_default_diffusion(
            {"model": "x", "enforce_eager": True, "lora_path": "/tmp/lora"}
        )
        ea = stages[0]["engine_args"]
        assert ea["enforce_eager"] is True
        assert ea["lora_path"] == "/tmp/lora"

    def test_diffusion_kv_mode_roundtrip(self, monkeypatch):
        from vllm_omni.platforms import current_omni_platform

        monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
        od = _roundtrip_diffusion_config(
            model="x",
            diffusion_kv_mode="paged_scheduler",
            diffusion_kv_max_rows_per_request=2,
        )

        assert od.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER
        assert od.diffusion_kv_max_rows_per_request == 2

    def test_diffusion_kv_sizing_fields_roundtrip(self, monkeypatch):
        monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda self: 29500)
        od = _roundtrip_diffusion_config(
            model="x",
            kv_cache_memory_bytes=4096,
            gpu_memory_utilization=0.75,
            max_num_batched_tokens=2048,
            max_model_len=4096,
        )

        assert od.kv_cache_memory_bytes == 4096
        assert od.gpu_memory_utilization == 0.75
        assert od.max_num_batched_tokens == 2048
        assert od.max_model_len == 4096

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("enable_sleep_mod", None),
            ("enable_lora", True),
        ],
    )
    def test_unowned_raw_field_is_rejected(self, field_name, value):
        with pytest.raises(ValueError, match=field_name):
            StageConfigFactory.create_default_diffusion({"model": "x", field_name: value})


def test_qwen_image_edit_plus_sets_generic_multimodal_limit():
    od_config = OmniDiffusionConfig(model="Qwen/Qwen-Image-Edit-2511", model_class_name="QwenImageEditPlusPipeline")

    od_config.update_multimodal_support()

    assert od_config.supports_multimodal_inputs is True
    assert od_config.max_multimodal_image_inputs == QWEN_IMAGE_EDIT_PLUS_MAX_INPUT_IMAGES


def test_vae_fast_path_roundtrip():
    assert _roundtrip_diffusion_config(model="x").vae_fast_path == "lossless"
    od = _roundtrip_diffusion_config(model="x", vae_fast_path="channels_last")
    assert od.vae_fast_path == "channels_last"


def test_invalid_vae_fast_path_is_rejected():
    with pytest.raises(ValueError, match="vae_fast_path"):
        OmniDiffusionConfig(model="x", vae_fast_path="fast")


def test_vae_stack_tiles_roundtrip():
    assert _roundtrip_diffusion_config(model="x").vae_stack_tiles is True
    assert _roundtrip_diffusion_config(model="x", vae_stack_tiles=False).vae_stack_tiles is False


@pytest.mark.parametrize("flag", ["vae_tile_auto_batch", "vae_tile_graph"])
def test_vae_tile_runner_flags_roundtrip(flag):
    assert getattr(_roundtrip_diffusion_config(model="x"), flag) is False
    od = _roundtrip_diffusion_config(model="x", vae_use_tiling=True, **{flag: True})
    assert getattr(od, flag) is True


def test_vae_encode_fast_path_roundtrip():
    assert _roundtrip_diffusion_config(model="x").vae_encode_fast_path == "lossless"
    od = _roundtrip_diffusion_config(model="x", vae_fast_path="off", vae_encode_fast_path="channels_last")
    assert od.vae_fast_path == "off"
    assert od.vae_encode_fast_path == "channels_last"


def test_invalid_vae_encode_fast_path_is_rejected():
    with pytest.raises(ValueError, match="vae_encode_fast_path"):
        OmniDiffusionConfig(model="x", vae_encode_fast_path="fast")


def test_flux2_klein_sets_generic_multimodal_limit():
    od_config = OmniDiffusionConfig(
        model="black-forest-labs/FLUX.2-klein-9B",
        model_class_name="Flux2KleinPipeline",
    )

    od_config.update_multimodal_support()

    assert od_config.supports_multimodal_inputs is True
    assert od_config.max_multimodal_image_inputs == FLUX2_KLEIN_MAX_INPUT_IMAGES


def test_task_type_roundtrip():
    od = _roundtrip_diffusion_config(model="x", task_type="model-defined-task")
    assert od.task_type == "model-defined-task"


def test_architecture_name_resolves_via_pipeline_class_fallback():
    # Direct hit: the architecture name itself is the metadata table key.
    qwen_od_config = OmniDiffusionConfig(
        model="Qwen/Qwen-Image-Edit-2511",
        model_class_name="QwenImageEditPlusPipeline",
    )
    qwen_od_config.update_multimodal_support()

    assert qwen_od_config.supports_multimodal_inputs is True
    assert qwen_od_config.max_multimodal_image_inputs == QWEN_IMAGE_EDIT_PLUS_MAX_INPUT_IMAGES

    # Fallback: the HF architecture name differs from the internal pipeline class
    # name, so ``get_diffusion_model_metadata`` must consult ``_DIFFUSION_MODELS``
    # and resolve the metadata via the pipeline class name.
    hunyuan_od_config = OmniDiffusionConfig(
        model="tencent/HunyuanImage-3.0-Instruct",
        model_class_name="HunyuanImage3ForCausalMM",
    )
    hunyuan_od_config.update_multimodal_support()

    assert hunyuan_od_config.supports_multimodal_inputs is True
    assert hunyuan_od_config.max_multimodal_image_inputs == HUNYUAN_IMAGE3_MAX_INPUT_IMAGES


def test_architecture_only_checkpoint_propagates_multimodal_limit(tmp_path):
    """A config.json-only checkpoint must expose its image-input capability."""
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["HunyuanImage3ForCausalMM"]}),
        encoding="utf-8",
    )

    od_config = OmniDiffusionConfig(model=str(tmp_path))
    od_config.enrich_config()

    assert od_config.model_class_name == "HunyuanImage3ForCausalMM"
    assert od_config.supports_multimodal_inputs is True
    assert od_config.max_multimodal_image_inputs == HUNYUAN_IMAGE3_MAX_INPUT_IMAGES


def test_additional_config_roundtrip():
    additional_config = {"torchair_graph_config": {"enabled": True}}
    od = _roundtrip_diffusion_config(model="x", additional_config=additional_config)
    assert od.additional_config == additional_config


def test_vae_spatial_temporal_chunk_size_roundtrip():
    assert _roundtrip_diffusion_config(model="x").vae_spatial_temporal_chunk_size is None
    assert (
        _roundtrip_diffusion_config(model="x", vae_spatial_temporal_chunk_size=2).vae_spatial_temporal_chunk_size == 2
    )


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "4"])
def test_invalid_vae_spatial_temporal_chunk_size(value):
    with pytest.raises(ValueError, match="vae_spatial_temporal_chunk_size"):
        OmniDiffusionConfig(model="x", vae_spatial_temporal_chunk_size=value)
