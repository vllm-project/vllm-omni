# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Tests for Omni config utils. For stability, these tests should largely be
invariant to the specific attributes of vLLM config except in cases where we
explicitly patch values that differ from vLLM.
"""

import inspect
import json
import os
import shutil
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError
from transformers import AutoConfig, PretrainedConfig, Qwen3OmniMoeConfig
from vllm.config import VllmConfig
from vllm.config.utils import hash_config
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState

from tests.helpers.mock import patch_hf_snapshot_download
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.model import OmniModelConfig
from vllm_omni.distributed.omni_connectors.utils.initialization import (
    load_omni_transfer_config,
    resolve_omni_kv_config_for_stage,
)
from vllm_omni.engine.arg_utils import _ARCH_TO_MODEL_TYPE, OmniEngineArgs
from vllm_omni.engine.stage_init_utils import build_engine_args_dict, build_vllm_config, get_stage_connector_spec
from vllm_omni.platforms import current_omni_platform
from vllm_omni.transformers_utils.configs.chatterbox import ChatterboxConfig
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# Explicit so engine configs with connectors build on any platform.
AR_WORKER_CLS = "vllm_omni.worker.gpu_ar_worker.GPUARWorker"


def test_build_vllm_config_upgrades_inc_quantization(tmp_path, mocker):
    from transformers import LlamaConfig
    from vllm.config import DeviceConfig, ModelConfig
    from vllm.model_executor.layers.quantization.inc import INCConfig

    from vllm_omni.quantization.inc_config import OmniINCConfig

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, enforce_eager=True),
        device_config=DeviceConfig(device="cpu"),
        quant_config=INCConfig(weight_bits=4, group_size=128, sym=True),
    )
    mocker.patch.object(OmniEngineArgs, "create_engine_config", return_value=config)

    upgraded, _ = build_vllm_config(
        SimpleNamespace(final_output_type=None), model=str(tmp_path), engine_args_dict={"model": str(tmp_path)}
    )

    assert isinstance(upgraded.quant_config, OmniINCConfig)
    assert upgraded.num_hash_lookahead_tokens == config.num_hash_lookahead_tokens


@pytest.mark.parametrize("logits_processor", [LogitBiasState, None], ids=["logit_bias", "audex_cfg"])
def test_stage_runner_selects_matching_input_processor_validator(logits_processor):
    from vllm.sampling_params import SamplingParams

    from vllm_omni.model_executor.models.audex.cfg import AudexCFGLogitsProcessor

    # v0.34 removed Model Runner V1 together with the VLLM_USE_V2_MODEL_RUNNER
    # preference; every stage now validates request params through the single
    # `build_custom_logits_processors_params_validator` path, which calls each
    # processor class's `validate_params` (the V2 interface). AudexCFGLogitsProcessor
    # keeps its cfg_role/cfg_scale validation there.
    if logits_processor is None:
        logits_processor = AudexCFGLogitsProcessor
    config = VllmConfig()
    model_config = object.__new__(OmniModelConfig)
    model_config.runner_type = "generate"
    model_config.logits_processors = [logits_processor]
    config.model_config = model_config
    processor = object.__new__(InputProcessor)
    processor.vllm_config, processor.model_config = config, model_config
    validator = processor._build_logits_processors_params_validator()
    validator(SamplingParams(extra_args={"cfg_role": "cond", "cfg_scale": 1.5}))
    if logits_processor is AudexCFGLogitsProcessor:
        with pytest.raises(VLLMValidationError, match="cfg_role"):
            validator(SamplingParams(extra_args={"cfg_role": "invalid"}))


@pytest.mark.parametrize("use_v2", [False, True])
def test_plain_vllm_config_retains_upstream_runner_preference(monkeypatch, use_v2):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", str(int(use_v2)))
    assert not hasattr(VllmConfig(), "use_v2_model_runner")
    assert OmniEngineArgs().use_v2_model_runner
    with pytest.raises(ValueError, match="Model Runner V1 is not supported"):
        OmniEngineArgs(use_v2_model_runner=False)


def test_sync_config_is_omni():
    """Ensure create_model_config gives the right type."""
    cfg = OmniEngineArgs().create_model_config()
    assert isinstance(cfg, OmniModelConfig)


def test_session_mode_reaches_omni_model_config():
    assert OmniEngineArgs().create_model_config().session_mode == "turn"
    assert OmniEngineArgs(session_mode="duplex").create_model_config().session_mode == "duplex"


def test_default_stage_id_is_concrete_int():
    """Ensure `stage_id` stays safe for downstream arithmetic/indexing."""
    engine_args = OmniEngineArgs()

    assert engine_args.stage_id == 0
    assert isinstance(engine_args.stage_id, int)
    assert engine_args.log_stats is False

    cfg = engine_args.create_model_config()
    assert cfg.stage_id == 0


@pytest.mark.parametrize(
    ("is_npu", "arch", "defer", "checkpoint_quant"),
    [
        (True, "HunyuanImage3ForCausalMM", True, None),
        (True, "HunyuanImage3ForCausalMM", True, "ascend"),
        (False, "HunyuanImage3ForCausalMM", False, None),
        (True, "OtherModel", False, None),
    ],
)
def test_hunyuan_ascend_moe_quantization(monkeypatch, tmp_path, is_npu, arch, defer, checkpoint_quant):
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: is_npu)
    monkeypatch.setattr(OmniEngineArgs, "_ensure_omni_models_registered", lambda self: None)
    args = OmniEngineArgs(
        model=str(tmp_path),
        model_arch=arch,
        model_stage="AR",
        quantization_config={"moe": {"weight": "int8_per_channel_static"}},
    )
    recipe = args.quantization_config
    assert recipe is not None

    def build_config(engine_args):
        assert engine_args.quantization_config is (None if defer else recipe)
        return SimpleNamespace(quantization=checkpoint_quant, quantization_config=engine_args.quantization_config)

    monkeypatch.setattr(EngineArgs, "create_model_config", build_config)
    monkeypatch.setattr(OmniModelConfig, "from_vllm_model_config", lambda model_config, **kwargs: model_config)
    if checkpoint_quant:
        with pytest.raises(ValueError, match="floating-point checkpoint weights"):
            args.create_model_config()
    else:
        assert args.create_model_config().quantization_config is recipe
    assert args.quantization_config is recipe


def test_topology_owned_model_fields_reach_omni_model_config(monkeypatch):
    """Keep pipeline-owned model fields intact through the engine adapter."""
    captured: dict[str, object] = {}
    baseline_config = Mock()
    worker_module = types.ModuleType("test_connector_worker")

    class ConnectorRunner(OmniConnectorModelRunnerMixin):
        pass

    class ConnectorWorker:
        model_runner_cls = ConnectorRunner

    setattr(worker_module, "ConnectorWorker", ConnectorWorker)
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)

    monkeypatch.setattr(OmniEngineArgs, "_ensure_omni_models_registered", lambda _self: None)
    monkeypatch.setattr(EngineArgs, "create_model_config", lambda _self: baseline_config)

    def capture_omni_config(_cls, model_config, **omni_kwargs):
        assert model_config is baseline_config
        captured.update(omni_kwargs)
        return baseline_config

    monkeypatch.setattr(
        OmniModelConfig,
        "from_vllm_model_config",
        classmethod(capture_omni_config),
    )

    OmniEngineArgs(
        stage_id=1,
        requires_full_payload_input=True,
        supports_resumable_speech=True,
        scheduling_metadata_adapter="pipeline.Adapter",
        worker_cls="test_connector_worker.ConnectorWorker",
    ).create_model_config()

    assert captured["requires_full_payload_input"] is True
    assert captured["supports_resumable_speech"] is True
    assert captured["scheduling_metadata_adapter"] == "pipeline.Adapter"


def test_stage_without_connector_configuration_accepts_plain_runner(monkeypatch):
    worker_module = types.ModuleType("test_async_scheduler_worker")

    class WorkerWithoutConnector:
        model_runner_cls = object

    setattr(worker_module, "WorkerWithoutConnector", WorkerWithoutConnector)
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)

    args = OmniEngineArgs(
        stage_id=1,
        async_chunk=True,
        worker_cls="test_async_scheduler_worker.WorkerWithoutConnector",
    )

    assert args.requires_full_payload_input is False


def test_full_payload_capability_requires_selected_worker_connector(monkeypatch):
    worker_module = types.ModuleType("test_worker_without_connector")

    class WorkerWithoutConnector:
        model_runner_cls = object

    setattr(worker_module, "WorkerWithoutConnector", WorkerWithoutConnector)
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)

    with pytest.raises(ValueError, match="does not provide an Omni connector model runner"):
        OmniEngineArgs(
            stage_id=1,
            requires_full_payload_input=True,
            worker_cls="test_worker_without_connector.WorkerWithoutConnector",
        )


def test_full_payload_capability_validates_platform_selected_worker(monkeypatch):
    worker_module = types.ModuleType("test_platform_worker_without_connector")

    class WorkerWithoutConnector:
        model_runner_cls = object

    setattr(worker_module, "WorkerWithoutConnector", WorkerWithoutConnector)
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    monkeypatch.setattr(
        current_omni_platform,
        "get_omni_ar_worker_cls",
        lambda: "test_platform_worker_without_connector.WorkerWithoutConnector",
    )

    with pytest.raises(ValueError, match="does not provide an Omni connector model runner"):
        OmniEngineArgs(
            stage_id=1,
            requires_full_payload_input=True,
            worker_type="ar",
        )


def test_multimodal_kwarg_overrides(monkeypatch):
    """Ensure that overrides in the multimodal config are preserved."""
    sig = inspect.signature(OmniEngineArgs)
    default_mm_cache = sig.parameters["mm_processor_cache_gb"].default
    override_val = default_mm_cache + 1

    fake_model_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(mm_processor_cache_gb=override_val),
    )

    def _fake_parent_create_model_config(self):
        assert self.mm_processor_cache_gb == override_val
        return fake_model_config

    monkeypatch.setattr(EngineArgs, "create_model_config", _fake_parent_create_model_config)
    monkeypatch.setattr(OmniModelConfig, "from_vllm_model_config", lambda model_config, **_: model_config)

    cfg = OmniEngineArgs(
        model="Qwen/Qwen2-VL-2B-Instruct",
        mm_processor_cache_gb=override_val,
    ).create_model_config()

    assert cfg.multimodal_config is not None
    assert cfg.multimodal_config.mm_processor_cache_gb == override_val


def test_from_vllm_config_validates_invalid_omni_kwargs():
    """Ensure omni-specific field validation catches invalid keys."""
    model_config = EngineArgs().create_model_config()
    with pytest.raises(ValueError, match="Unexpected omni kwarg"):
        OmniModelConfig.from_vllm_model_config(model_config, foo="bar")


def test_from_vllm_config_validates_bad_omni_kwarg_types():
    """Ensure omni-specific field validation catches type errors."""
    model_config = EngineArgs().create_model_config()
    with pytest.raises(ValidationError):
        OmniModelConfig.from_vllm_model_config(model_config, stage_id="not_an_int")


def test_default_all_values_are_initialized():
    """Ensure omni-specific field initializes all fields"""
    model_config = EngineArgs().create_model_config()
    cfg = OmniModelConfig.from_vllm_model_config(model_config)

    # Test a primitive
    assert cfg.model_stage == "thinker"
    # Test a field initialized with a default factory
    assert cfg.stage_connector_config == {
        "name": "SharedMemoryConnector",
        "extra": {},
    }

    # Ensure that hf_config is initialized on model_config in the vLLM by ModelConfig's
    # __post_init__, and that the hf_config is copied over to the OmniModelConfig;
    # we explicitly set this since the field sets init=False
    assert isinstance(model_config.hf_config, PretrainedConfig)
    assert cfg.hf_config is model_config.hf_config

    # Ensure that we can convert it to a string; this will convert
    # all attributes, so should raise if we have attributes that are
    # not initialized correctly, e.g., due to default factories
    str(cfg)


@pytest.mark.parametrize("stage_id", [0, 1])
def test_compute_hash_is_stable_across_launches(stage_id):
    """Ensure relaunching the same deploy config gives a stage the same compile cache hash."""

    def get_model_config_hash() -> str:
        # Transfer config & kv connector config currently contain UUIDs, which should not affect the compile key
        transfer_config = load_omni_transfer_config(get_deploy_config_path("qwen3_tts.yaml"))
        kv_connector_config = resolve_omni_kv_config_for_stage(transfer_config, stage_id)[0]
        vllm_config = OmniEngineArgs(
            worker_cls=AR_WORKER_CLS,
            stage_connector_spec=get_stage_connector_spec(transfer_config, stage_id, async_chunk=True),
            omni_kv_config={"connector_config": kv_connector_config},
        ).create_engine_config()
        # vLLM keys its torch.compile and AOT caches on this hash.
        return hash_config(vllm_config)

    first_hash = get_model_config_hash()
    second_hash = get_model_config_hash()
    assert first_hash == second_hash


def test_scheduler_window_policy_preserves_the_model_compile_key():
    config = OmniEngineArgs(worker_cls=AR_WORKER_CLS).create_engine_config()
    assert "scheduler_window_policy" not in config.model_config.compile_factors()
    original = hash_config(config)
    config.model_config.scheduler_window_policy = (
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv.MiniCPMO45SchedulerWindowPolicy"
    )
    assert hash_config(config) == original


def test_compute_hash_keeps_stage_connector_settings():
    """Ensure connector settings that models read (e.g. codec chunk size) still change the hash."""

    def get_model_config_hash(num_frames: int) -> str:
        vllm_config = OmniEngineArgs(
            worker_cls=AR_WORKER_CLS,
            stage_connector_spec={"name": "SharedMemoryConnector", "extra": {"codec_chunk_frames": num_frames}},
        ).create_engine_config()
        return hash_config(vllm_config)

    first_hash = get_model_config_hash(num_frames=25)
    second_hash = get_model_config_hash(num_frames=50)
    assert first_hash != second_hash


def test_qwen3_tts_codec_frame_rate_patching():
    """Ensure the patch for qwen3 tts is applied correctly when creating the omni config."""
    # Create a vLLM ModelConfig
    vllm_config = EngineArgs().create_model_config()

    # Create a mock talking config with a dummy value for position_id_per_seconds
    mock_talker_config = SimpleNamespace()
    mock_talker_config.position_id_per_seconds = 12.3
    vllm_config.hf_config.talker_config = mock_talker_config

    # Ensure creating the config for a Qwen3TTSTalkerForConditionalGenerationARVLLM
    # model calls the patch func to apply position_id_per_seconds from the talker
    # config to the config's codec_frame_rate_hz
    omni_config = OmniModelConfig.from_vllm_model_config(
        vllm_config,
        model_arch="Qwen3TTSTalkerForConditionalGenerationARVLLM",
    )

    # Verify codec_frame_rate_hz was patched
    assert omni_config.codec_frame_rate_hz == 12.3


def test_qwen3_tts_startup_task_type_is_validated():
    vllm_config = EngineArgs().create_model_config()

    config = OmniModelConfig.from_vllm_model_config(
        vllm_config,
        model_arch="Qwen3TTSTalkerForConditionalGenerationARVLLM",
        task_type="Base",
    )
    assert config.task_type == "Base"

    with pytest.raises(ValueError, match="Qwen3-TTS --task-type must be one of"):
        OmniModelConfig.from_vllm_model_config(
            vllm_config,
            model_arch="Qwen3TTSTalkerForConditionalGenerationARVLLM",
            task_type="fl2va",
        )


def test_qwen3_tts_code2wav_injects_max_position_embeddings(monkeypatch):
    """Ensure Code2Wav mirrors stage max_model_len into nested HF overrides.

    Qwen3-TTS Code2Wav is a pure decoder stage whose runtime max_model_len can
    legitimately exceed the base checkpoint's default text max length. Recent
    vLLM validates these values during ModelConfig creation, so we inject
    ``talker_config.max_position_embeddings`` before delegating to vLLM.
    """
    captured: dict[str, object] = {}
    baseline_config = Mock()

    def fake_create_model_config(self):
        captured["hf_overrides"] = self.hf_overrides
        return baseline_config

    monkeypatch.setattr(EngineArgs, "create_model_config", fake_create_model_config)
    monkeypatch.setattr(
        OmniModelConfig,
        "from_vllm_model_config",
        classmethod(lambda cls, model_config, **omni_kwargs: model_config),
    )

    OmniEngineArgs(
        model_arch="Qwen3TTSCode2Wav",
        max_model_len=65536,
    ).create_model_config()

    assert captured["hf_overrides"] == {
        "architectures": ["Qwen3TTSCode2Wav"],
        "talker_config": {
            "max_position_embeddings": 65536,
        },
    }


@pytest.mark.parametrize(
    ("model", "model_arch", "subfolder"),
    [
        ("remote/cosyvoice3", "CosyVoice3Model", "CosyVoice-BlankEN"),
    ],
)
def test_remote_tokenizer_subfolder_download_does_not_report_failure(
    tmp_path,
    monkeypatch,
    mocker,
    model,
    model_arch,
    subfolder,
):
    """A successful remote tokenizer download must not enter the error path."""
    tokenizer_dir = tmp_path / subfolder
    tokenizer_dir.mkdir()
    baseline_config = Mock()
    warning = mocker.patch("vllm_omni.engine.arg_utils.logger.warning")

    patch_hf_snapshot_download(monkeypatch, lambda *args, **kwargs: str(tmp_path), hf_home=tmp_path)
    monkeypatch.setattr(OmniEngineArgs, "_patch_empty_hf_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(EngineArgs, "create_model_config", lambda _self: baseline_config)
    monkeypatch.setattr(
        OmniModelConfig,
        "from_vllm_model_config",
        classmethod(lambda cls, model_config, **omni_kwargs: model_config),
    )

    args = OmniEngineArgs(model=model, model_arch=model_arch)
    assert args.create_model_config() is baseline_config
    assert args.tokenizer == str(tokenizer_dir)
    warning.assert_not_called()


@pytest.mark.parametrize(
    ("model_arch", "model_type"),
    [
        ("IndexTTS25TalkerForConditionalGeneration", "indextts2_5"),
        (
            "Confucius4TTSTalkerForConditionalGeneration",
            "confucius4_tts",
        ),
    ],
)
def test_patch_missing_local_hf_config(
    tmp_path,
    model_arch,
    model_type,
):
    """Native model bundles may only contain a checkpoints/ directory."""
    (tmp_path / "checkpoints").mkdir()
    args = object.__new__(OmniEngineArgs)
    args.model = str(tmp_path)
    args.model_arch = model_arch
    args.hf_config_path = None

    try:
        args._patch_empty_hf_config(model_type)

        assert args.hf_config_path is not None
        config_path = args.hf_config_path + "/config.json"
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)
        assert config == {
            "model_type": model_type,
            "architectures": [model_arch],
        }
    finally:
        if hasattr(args, "_temp_config_dir"):
            shutil.rmtree(args._temp_config_dir, ignore_errors=True)


@pytest.mark.parametrize(
    "config_entry",
    ["malformed", "directory", "broken_symlink", "permission_error"],
)
def test_non_missing_local_hf_config_error_reaches_parent_loader(tmp_path, monkeypatch, config_entry):
    """Non-missing config errors must reach vLLM's normal loader."""
    config_path = tmp_path / "config.json"
    loader_error: Exception
    if config_entry == "malformed":
        config_path.write_text("{not valid json", encoding="utf-8")
        loader_error = json.JSONDecodeError("invalid config", "{not valid json", 1)
    elif config_entry == "directory":
        config_path.mkdir()
        loader_error = IsADirectoryError(str(config_path))
    elif config_entry == "broken_symlink":
        config_path.symlink_to(tmp_path / "missing-target.json")
        loader_error = FileNotFoundError(str(config_path))
    else:
        config_path.write_text("{}", encoding="utf-8")
        loader_error = PermissionError(str(config_path))

    parent_inputs = {}

    def controlled_get_config_dict(cls, model, **kwargs):
        if model == str(tmp_path):
            raise loader_error
        with open(os.path.join(model, "config.json"), encoding="utf-8") as config_file:
            return json.load(config_file), {}

    def fake_parent_create_model_config(self):
        parent_inputs["called"] = True
        parent_inputs["model"] = self.model
        parent_inputs["hf_config_path"] = self.hf_config_path
        config_root = self.hf_config_path or self.model
        parent_inputs["config_root"] = config_root
        return PretrainedConfig.get_config_dict(config_root)[0]

    monkeypatch.setattr(PretrainedConfig, "get_config_dict", classmethod(controlled_get_config_dict))
    monkeypatch.setattr(OmniEngineArgs, "_ensure_omni_models_registered", lambda self: True)
    monkeypatch.setattr(EngineArgs, "create_model_config", fake_parent_create_model_config)
    monkeypatch.setattr(
        OmniModelConfig,
        "from_vllm_model_config",
        classmethod(lambda cls, model_config, **omni_kwargs: model_config),
    )

    args = OmniEngineArgs(
        model=str(tmp_path),
        model_arch="IndexTTS25TalkerForConditionalGeneration",
    )

    with pytest.raises(type(loader_error)) as exc_info:
        args.create_model_config()

    assert str(exc_info.value) == str(loader_error)
    assert parent_inputs["called"] is True
    assert parent_inputs["model"] == str(tmp_path)
    assert parent_inputs["config_root"] == str(tmp_path)
    assert parent_inputs["hf_config_path"] is None
    assert args.model == str(tmp_path)
    assert args.hf_config_path is None
    assert not hasattr(args, "_temp_config_dir")


def test_patch_valid_hf_config_without_model_type_preserves_keys(tmp_path):
    """A valid partial config should be copied before required keys are added."""
    original_config = {
        "hidden_size": 1024,
        "custom_key": {"nested": True},
    }
    (tmp_path / "config.json").write_text(json.dumps(original_config), encoding="utf-8")
    args = object.__new__(OmniEngineArgs)
    args.model = str(tmp_path)
    args.model_arch = "IndexTTS25TalkerForConditionalGeneration"
    args.hf_config_path = None

    try:
        args._patch_empty_hf_config("indextts2_5")

        assert args.hf_config_path is not None
        with open(os.path.join(args.hf_config_path, "config.json"), encoding="utf-8") as config_file:
            patched_config = json.load(config_file)
        assert patched_config["hidden_size"] == original_config["hidden_size"]
        assert patched_config["custom_key"] == original_config["custom_key"]
        assert patched_config["model_type"] == "indextts2_5"
        assert patched_config["architectures"] == ["IndexTTS25TalkerForConditionalGeneration"]
    finally:
        if hasattr(args, "_temp_config_dir"):
            shutil.rmtree(args._temp_config_dir, ignore_errors=True)


def test_remote_hf_config_error_reaches_parent_loader(monkeypatch):
    """Remote resolution failures must stay on vLLM's normal error path."""
    loader_error = OSError("remote config resolution failed")
    parent_inputs = {}

    monkeypatch.setattr("vllm.engine.arg_utils.get_model_path", lambda model, _revision=None: model)

    def controlled_get_config_dict(cls, model, **kwargs):
        raise loader_error

    def fake_parent_create_model_config(self):
        parent_inputs["called"] = True
        parent_inputs["model"] = self.model
        parent_inputs["hf_config_path"] = self.hf_config_path
        return PretrainedConfig.get_config_dict(self.model)[0]

    monkeypatch.setattr(PretrainedConfig, "get_config_dict", classmethod(controlled_get_config_dict))
    monkeypatch.setattr(OmniEngineArgs, "_ensure_omni_models_registered", lambda self: True)
    monkeypatch.setattr(EngineArgs, "create_model_config", fake_parent_create_model_config)

    args = OmniEngineArgs(
        model="remote/model",
        model_arch="IndexTTS25TalkerForConditionalGeneration",
    )

    with pytest.raises(OSError) as exc_info:
        args.create_model_config()

    assert str(exc_info.value) == str(loader_error)
    assert parent_inputs["called"] is True
    assert parent_inputs["model"] == "remote/model"
    assert parent_inputs["hf_config_path"] is None
    assert args.model == "remote/model"
    assert args.hf_config_path is None
    assert not hasattr(args, "_temp_config_dir")


def test_stage_specific_text_config_override():
    """Stage swap must refresh hf_text_config, dependent attrs, and model_arch_config."""
    vllm_config = EngineArgs().create_model_config()
    vllm_config.disable_sliding_window = True
    thinker_mac = vllm_config.model_arch_config

    talker_num_heads = max(2, thinker_mac.total_num_attention_heads // 2)
    talker_num_kv_heads = max(1, talker_num_heads // 8)
    talker_head_dim = 128
    stage_text_config = SimpleNamespace(
        sliding_window=4096,
        attention_chunk_size=2048,
        max_position_embeddings=4096,
        num_attention_heads=talker_num_heads,
        num_key_value_heads=talker_num_kv_heads,
        head_dim=talker_head_dim,
        hidden_size=talker_num_heads * talker_head_dim,
        vocab_size=thinker_mac.vocab_size,
        num_hidden_layers=4,
    )

    vllm_config.hf_text_config = SimpleNamespace()
    vllm_config.hf_config.thinker_config = SimpleNamespace(get_text_config=lambda: stage_text_config)

    omni_config = OmniModelConfig.from_vllm_model_config(
        vllm_config,
        hf_config_name="thinker_config",
    )

    assert omni_config.hf_text_config is stage_text_config
    assert omni_config.attention_chunk_size == 2048
    assert omni_config.max_model_len == 4096
    assert omni_config.hf_text_config.sliding_window is None

    stage_mac = omni_config.model_arch_config
    assert stage_mac is not thinker_mac
    assert stage_mac.total_num_attention_heads == talker_num_heads
    assert stage_mac.total_num_kv_heads == talker_num_kv_heads
    assert stage_mac.head_size == talker_head_dim

    parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
    )
    assert omni_config.get_num_attention_heads(parallel_config) == talker_num_heads
    assert omni_config.get_num_kv_heads(parallel_config) == talker_num_kv_heads
    assert omni_config.get_head_size() == talker_head_dim


def test_non_override_ar_stage_inputs_embeds_size_matches_hidden_size():
    """A stage without an embedding-size override keeps the default input width."""
    vllm_config = EngineArgs().create_model_config()
    vllm_config.hf_config = Qwen3OmniMoeConfig(enable_audio_output=True)

    omni_config = OmniModelConfig.from_vllm_model_config(
        vllm_config,
        model_stage="talker",
        hf_config_name="talker_config",
    )

    assert (
        getattr(
            omni_config.hf_config.talker_config,
            "embedding_size",
            None,
        )
        is None
    )
    assert omni_config.get_inputs_embeds_size() == omni_config.hf_text_config.hidden_size


# For https://github.com/vllm-project/vllm-omni/issues/3293
def test_tensor_parallel_size_none_is_handled():
    """Ensure the tensor parallel size of None isn't forwarded."""
    engine_args = OmegaConf.create({"stage_id": 0, "engine_args": {"tensor_parallel_size": None}})
    args = build_engine_args_dict(
        engine_args,
        model="Qwen/Qwen2-VL-2B-Instruct",
    )
    assert isinstance(args, dict)
    assert "tensor_parallel_size" not in args


# For https://github.com/vllm-project/vllm-omni/issues/7564
def test_from_cli_args_preserves_text_encoder_tp_size():
    """`--text-encoder-tp-size` must survive from_cli_args field filtering.

    Library callers build engine args via ``OmniEngineArgs.from_cli_args``;
    the dataclass field filter drops any namespace attribute the dataclass
    does not declare, silently resetting the diffusion text-encoder TP to 1.
    """
    engine_args = OmniEngineArgs.from_cli_args(
        SimpleNamespace(text_encoder_tp_size=2),
    )
    assert engine_args.text_encoder_tp_size == 2


# For https://github.com/vllm-project/vllm-omni/issues/7564
def test_text_encoder_tp_size_reaches_default_diffusion_parallel_config():
    """The preserved CLI value must land in DiffusionParallelConfig.

    Forward the preserved explicit override to the generic diffusion
    fallback, which resolves it through
    ``DiffusionParallelConfig.from_stage_overrides``. Serializing all engine
    defaults would also forward unrelated LLM-only fields to strict diffusion
    ingress, unlike the explicit-kwargs library entrypoint.
    """
    from vllm_omni.config.config_factory import StageConfigFactory

    engine_args = OmniEngineArgs.from_cli_args(
        SimpleNamespace(text_encoder_tp_size=2),
    )
    stage_cfg = StageConfigFactory.create_default_diffusion(
        {"text_encoder_tp_size": engine_args.text_encoder_tp_size},
    )[0]

    parallel_config = stage_cfg["engine_args"]["parallel_config"]
    assert parallel_config["text_encoder_tp_size"] == 2


# Chatterbox's Hub repository ships no config.json, so a config-less
# directory or Hub id gets one written; a config.json that exists but fails
# to load stays on vLLM's error path.
def chatterbox_args(model: str, model_arch: str = "ChatterboxForConditionalGeneration") -> OmniEngineArgs:
    return OmniEngineArgs(model=model, model_arch=model_arch, skip_tokenizer_init=True)


def _patched_config(args: OmniEngineArgs) -> dict:
    with open(os.path.join(args.hf_config_path, "config.json"), encoding="utf-8") as config_file:
        return json.load(config_file)


def test_config_less_chatterbox_directory_gets_a_config_written(tmp_path):
    """The engine writes a config.json naming the model type, loads the directory through it, and removes it."""
    args = chatterbox_args(str(tmp_path))

    model_config = args.create_model_config()

    config = model_config.hf_config
    assert isinstance(config, ChatterboxConfig)
    assert config.architectures == model_config.architectures == ["ChatterboxForConditionalGeneration"]
    assert not os.path.exists(args.hf_config_path) and not hasattr(args, "_temp_config_dir")


# The Hub is a remote service: its answers for the Hub id (no config.json, or
# one that exists but cannot be fetched) are stood in for here.
def no_config(cls, model, **kwargs):
    """The Hub's answer for a repository without a config.json."""
    raise OSError("no config")


def test_config_less_chatterbox_hub_id_gets_a_config_written(monkeypatch):
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", classmethod(no_config))
    monkeypatch.setattr("vllm_omni.engine.arg_utils.file_or_path_exists", lambda *a, **k: False)
    args = chatterbox_args("ResembleAI/chatterbox")
    try:
        # As create_model_config calls it: the model type comes from the architecture.
        args._patch_empty_hf_config(_ARCH_TO_MODEL_TYPE[args.model_arch])
        assert _patched_config(args) == {
            "model_type": "chatterbox",
            "architectures": ["ChatterboxForConditionalGeneration"],
        }
        # The engine then loads the written directory through AutoConfig.
        monkeypatch.undo()
        config = AutoConfig.from_pretrained(args.hf_config_path)
        assert isinstance(config, ChatterboxConfig)
        assert config.architectures == ["ChatterboxForConditionalGeneration"]
    finally:
        if hasattr(args, "_temp_config_dir"):
            shutil.rmtree(args._temp_config_dir, ignore_errors=True)


@pytest.mark.parametrize("model_arch", ["ChatterboxForConditionalGeneration", "CosyVoice3Model"])
def test_a_config_that_exists_but_fails_to_load_is_left_alone(tmp_path, model_arch):
    """The engine writes no config over a broken one; loading the directory fails on the file itself."""
    (tmp_path / "config.json").write_text("{")
    args = chatterbox_args(str(tmp_path), model_arch)

    with pytest.raises((OSError, ValueError)):
        args.create_model_config()

    assert args.hf_config_path is None
    assert not hasattr(args, "_temp_config_dir")


def test_chatterbox_hub_config_that_exists_but_fails_to_load_is_left_alone(monkeypatch):
    # The file exists but the Hub refuses it, as for a gated repository.
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", classmethod(no_config))
    monkeypatch.setattr("vllm_omni.engine.arg_utils.file_or_path_exists", lambda *a, **k: True)
    hub = chatterbox_args("ResembleAI/chatterbox")
    hub._patch_empty_hf_config("chatterbox")
    assert hub.hf_config_path is None


# For https://github.com/vllm-project/vllm-omni/issues/8503
# The non-parallel diffusion engine args the serve CLI registers on
# OrchestratorArgs and the stage engine consumes. Values differ from the
# OmniDiffusionConfig defaults so a silently reset field fails the check.
DIFFUSION_NON_PARALLEL_ENGINE_ARGS = [
    ("num_gpus", 4),
    ("model_class_name", "WanPipeline"),
    ("hsdp_weight_load_strategy", "shard"),
    ("diffusion_load_format", "dummy"),
    ("lora_path", ["./lora.safetensors"]),
    ("lora_backend", "distill"),
    ("lora_scale", 0.5),
    ("diffusers_load_kwargs", '{"local_files_only": true}'),
    ("diffusers_call_kwargs", '{"num_inference_steps": 20}'),
    ("diffusion_quantization_config", "fp8"),
    ("diffusion_attention_backend", "SDPA"),
    ("fastvideo_vsa_topk", 96),
    ("diffusion_attention_config", '{"default": {"backend": "SDPA"}}'),
    (
        "diffusion_attention_schedule",
        {
            "profiles": {"sparse": {"default": {"backend": "SDPA"}}},
            "default": [{"start": 2, "end": None, "profile": "sparse"}],
        },
    ),
    ("diffusion_compile_granularity", "whole"),
    ("diffusion_compile_dynamic", False),
    ("enable_cuda_graph_decode", False),
    ("cuda_graph_persistent_decode", True),
    ("enable_cfg_batching", True),
    ("cache_backend", "tea_cache"),
    ("cache_config", '{"steps": [1, 2]}'),
    ("video_output_transport", {"backend": "zmq"}),
    ("enable_cache_dit_summary", True),
    ("step_execution", True),
    ("vae_use_slicing", True),
    ("vae_use_tiling", True),
    ("vae_stack_tiles", False),
    ("vae_tile_auto_batch", True),
    ("vae_tile_graph", True),
    ("vae_fast_path", "channels_last"),
    ("vae_encode_fast_path", "off"),
    ("enable_multithread_weight_load", False),
    ("enable_broadcast_weight_load", True),
    ("num_weight_load_threads", 8),
    ("diffusion_offload_config", {"transformer": "cpu"}),
    ("enable_cpu_offload", True),
    ("enable_layerwise_offload", True),
    ("enable_distributed_layerwise_offload", True),
    ("enable_submodule_offload", True),
    ("dlo_use_allgather", False),
    ("dlo_resident_layers", 2),
    ("host_weight_runtime_mode", "preferred"),
    ("host_weight_runtime_root", "/tmp/hwr"),
    ("dlo_host_registration_limit_gib", 4.0),
    ("boundary_ratio", 0.875),
    ("flow_shift", 12.0),
    ("diffusion_kv_cache_dtype", "fp8_e4m3"),
    ("diffusion_kv_cache_skip_steps", "0-9"),
    ("diffusion_kv_cache_skip_layers", "25-30"),
    ("default_sampling_params", '{"0": {"guidance_scale": 5.0}}'),
    ("max_generated_image_size", 1048576),
    ("tts_max_instructions_length", 1000),
    ("enable_diffusion_pipeline_profiler", True),
]


# For https://github.com/vllm-project/vllm-omni/issues/8503
def test_from_cli_args_preserves_non_parallel_diffusion_engine_args():
    """Every non-parallel diffusion engine arg must survive from_cli_args.

    ``OmniEngineArgs.from_cli_args`` keeps only dataclass fields, so an arg
    the dataclass does not declare is silently dropped on the library path
    (#7652 covered ``text_encoder_tp_size``; the parallel knobs of #8037 are
    covered separately).
    """
    for knob, value in DIFFUSION_NON_PARALLEL_ENGINE_ARGS:
        engine_args = OmniEngineArgs.from_cli_args(SimpleNamespace(**{knob: value}))
        assert getattr(engine_args, knob) == value, f"{knob} was dropped"


# For https://github.com/vllm-project/vllm-omni/issues/8503
def test_non_parallel_diffusion_engine_args_reach_default_diffusion_config():
    """The preserved values must land where the diffusion stage reads them.

    Forward the explicit overrides to the generic diffusion fallback:
    ``cache_backend``/``step_execution``/``flow_shift`` are direct
    ``OmniDiffusionConfig`` fields and ``num_gpus`` resolves the
    data-parallel degree.
    """
    from vllm_omni.config.config_factory import StageConfigFactory

    overrides = {
        "cache_backend": "tea_cache",
        "step_execution": True,
        "flow_shift": 12.0,
        "num_gpus": 2,
        "enable_cuda_graph_decode": False,
        "cuda_graph_persistent_decode": True,
        "enable_cfg_batching": True,
        "vae_encode_fast_path": "off",
        "enable_submodule_offload": True,
    }
    engine_args = OmniEngineArgs.from_cli_args(SimpleNamespace(**overrides))
    stage_cfg = StageConfigFactory.create_default_diffusion(
        {name: getattr(engine_args, name) for name in overrides},
    )[0]

    resolved = stage_cfg["engine_args"]
    assert resolved["cache_backend"] == "tea_cache"
    assert resolved["step_execution"] is True
    assert resolved["flow_shift"] == 12.0
    assert resolved["parallel_config"]["data_parallel_size"] == 2
    assert resolved["enable_cuda_graph_decode"] is False
    assert resolved["cuda_graph_persistent_decode"] is True
    assert resolved["enable_cfg_batching"] is True
    assert resolved["vae_encode_fast_path"] == "off"
    assert resolved["enable_submodule_offload"] is True


@pytest.mark.parametrize(
    "worker_cls",
    ["vllm_omni.worker.gpu_ar_worker.GPUARWorker", "vllm_omni.worker.gpu_generation_worker.GPUGenerationWorker"],
)
def test_native_mrv2_worker_provides_connector_without_legacy_mixin(worker_cls):
    args = OmniEngineArgs(worker_cls=worker_cls, requires_full_payload_input=True)

    assert args.worker_cls == worker_cls


# For https://github.com/vllm-project/vllm-omni/issues/8037
# The diffusion parallel knobs the serve CLI registers and the engine must keep
# when engine args come from parsed CLI args. Values are not the
# DiffusionParallelConfig defaults, so a silently reset knob fails the check.
DIFFUSION_PARALLEL_KNBS = [
    ("ulysses_degree", 4),
    ("ulysses_mode", "advanced_uaa"),
    ("ulysses_overlap_chunks", 2),
    ("ulysses_a2a_backend", "copy_engine"),
    ("ring_degree", 2),
    ("allgather_degree", 8),
    ("use_hsdp", True),
    ("hsdp_shard_size", 2048),
    ("hsdp_replicate_size", 2),
    ("hsdp_shard_layers", 18),
    ("cfg_parallel_size", 2),
    ("vae_patch_parallel_size", 2),
    ("vae_parallel_mode", "spatial_shard_height"),
]


# For https://github.com/vllm-project/vllm-omni/issues/8037
def test_from_cli_args_applies_diffusion_parallel_knobs():
    """Every CLI-registered diffusion parallel knob must survive and be applied.

    ``OmniEngineArgs.from_cli_args`` keeps only dataclass fields, so a knob
    that ``OmniEngineArgs`` does not declare was silently reset to its
    ``DiffusionParallelConfig`` default (#7652 covered
    ``text_encoder_tp_size`` alone). Every value in the table differs from that
    default, so an ignored knob fails the second assertion too.
    """
    from vllm_omni.config.config_factory import StageConfigFactory

    for knob, value in DIFFUSION_PARALLEL_KNBS:
        engine_args = OmniEngineArgs.from_cli_args(SimpleNamespace(**{knob: value}))
        assert getattr(engine_args, knob) == value, f"{knob} was dropped"

        # Forward the preserved value rather than the table literal, so the
        # second assertion fails if ``from_cli_args`` dropped the knob.
        factory_kwargs = {knob: getattr(engine_args, knob)}
        if knob == "use_hsdp":
            # Standalone HSDP (all other parallelism at 1) cannot
            # auto-calculate its shard size; pass one explicitly.
            factory_kwargs["hsdp_shard_size"] = 2048
        if knob == "hsdp_shard_layers":
            # Partial sharding only exists under HSDP, which needs an explicit
            # shard size when no other parallelism sets one.
            factory_kwargs["use_hsdp"] = True
            factory_kwargs["hsdp_shard_size"] = 2048
        if knob == "ulysses_overlap_chunks":
            # The overlap runs on the copy-engine exchange.
            factory_kwargs["ulysses_a2a_backend"] = "copy_engine"
        stage_cfg = StageConfigFactory.create_default_diffusion(factory_kwargs)[0]
        parallel_config = stage_cfg["engine_args"]["parallel_config"]
        assert parallel_config[knob] == value, f"{knob} did not reach parallel_config"


@pytest.fixture
def hub_requests(monkeypatch):
    """Record every Hugging Face Hub HTTP request and fail it.

    huggingface_hub sends through ``httpx2`` (2.x) or ``httpx`` (1.x), so patch
    whichever client is installed rather than ``requests``.
    """
    import importlib

    import huggingface_hub.constants as hub_constants
    import vllm.transformers_utils.repo_utils as vllm_repo_utils

    sent = []

    def refuse(self, request, *args, **kwargs):
        sent.append(f"{request.method} {request.url}")
        raise ConnectionError(f"unexpected Hub request: {request.method} {request.url}")

    for module_name in ("httpx", "httpx2"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        monkeypatch.setattr(module.Client, "send", refuse)
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(vllm_repo_utils.time, "sleep", lambda _seconds: None)
    return sent


def _verified(path, revision=None, repo_id="org/model"):
    from vllm_omni.transformers_utils.repo_utils import VerifiedSnapshot

    return VerifiedSnapshot.from_download(repo_id, revision, str(path))


def _build_from_verified_snapshot(tmp_path, mocker, monkeypatch, revision, tokenizer_revision):
    from transformers import LlamaConfig
    from vllm.config import DeviceConfig, ModelConfig

    from vllm_omni.entrypoints import omni_base

    monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
    repo_id = "org/tiny-llama"
    snapshot = tmp_path / "snapshot"
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=1,
        num_key_value_heads=4,
        vocab_size=128,
    ).save_pretrained(snapshot)
    mocker.patch.object(omni_base, "file_or_path_exists", return_value=False)
    mocker.patch.object(omni_base, "download_weights_from_hf_specific", return_value=str(snapshot))
    model, verified_snapshot = omni_base.omni_snapshot_download(repo_id, revision=revision)
    assert model == repo_id
    stage_args = []

    def model_config_only(self, *args, **kwargs):
        stage_args.append((self.model, self.revision, self.tokenizer, self.tokenizer_revision))
        model_config: ModelConfig = self.create_model_config()
        return VllmConfig(model_config=model_config, device_config=DeviceConfig(device="cpu"))

    mocker.patch.object(OmniEngineArgs, "create_engine_config", autospec=True, side_effect=model_config_only)

    def build():
        return build_vllm_config(
            SimpleNamespace(final_output_type=None),
            model=repo_id,
            engine_args_dict={
                "model": repo_id,
                "revision": revision,
                "tokenizer_revision": tokenizer_revision,
                "skip_tokenizer_init": True,
                "enforce_eager": True,
            },
            verified_snapshot=verified_snapshot,
        )[0]

    return repo_id, str(snapshot), stage_args, build


@pytest.mark.parametrize(
    ("revision", "tokenizer_revision"),
    [(None, None), ("A", None), ("A", "A")],
    ids=["default", "revision", "same-tokenizer-revision"],
)
def test_build_vllm_config_loads_verified_snapshot_without_hub(
    tmp_path, mocker, monkeypatch, hub_requests, revision, tokenizer_revision
):
    """A repo already checked by omni_snapshot_download builds its stage config offline."""
    repo_id, snapshot, _, build = _build_from_verified_snapshot(
        tmp_path, mocker, monkeypatch, revision, tokenizer_revision
    )

    model_config = build().model_config

    assert hub_requests == []
    assert model_config.model == snapshot
    assert model_config.revision == revision
    assert model_config.tokenizer == snapshot
    assert model_config.tokenizer_revision == revision
    assert model_config.served_model_name == repo_id


def test_build_vllm_config_resolves_implicit_tokenizer_revision_on_hub(tmp_path, mocker, monkeypatch, hub_requests):
    """An omitted tokenizer pinned to another revision is not read from the model snapshot."""
    repo_id, _, stage_args, build = _build_from_verified_snapshot(tmp_path, mocker, monkeypatch, "A", "B")

    with pytest.raises((ValidationError, OSError)):
        build()

    assert stage_args == [(repo_id, "A", None, "B")]
    assert any(request.endswith(f"/api/models/{repo_id}/revision/A") for request in hub_requests)
    assert any(request.endswith(f"/api/models/{repo_id}/revision/B") for request in hub_requests)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, {"model": "SNAPSHOT", "served_model_name": "org/model"}),
        ({"tokenizer": "org/model"}, {"model": "SNAPSHOT", "tokenizer": "SNAPSHOT"}),
        ({"tokenizer": "org/tokenizer"}, {"model": "SNAPSHOT", "tokenizer": "org/tokenizer"}),
        ({"served_model_name": "alias"}, {"model": "SNAPSHOT", "served_model_name": "alias"}),
        ({"revision": "other"}, {"model": "org/model"}),
        ({"download_dir": "/elsewhere"}, {"model": "org/model"}),
        ({"model": "org/other"}, {"model": "org/other"}),
        (
            {"tokenizer": "org/model", "tokenizer_revision": "other"},
            {"model": "SNAPSHOT", "tokenizer": "org/model"},
        ),
        ({"code_revision": "other"}, {"model": "org/model"}),
        ({"revision": "v1", "code_revision": "v1"}, {"model": "SNAPSHOT"}),
        ({"tokenizer_revision": "other"}, {"model": "org/model", "tokenizer": None}),
        ({"revision": "v1", "tokenizer_revision": "other"}, {"model": "org/model", "tokenizer": None}),
        ({"revision": "v1", "tokenizer_revision": "v1"}, {"model": "SNAPSHOT", "tokenizer": None}),
    ],
    ids=[
        "default",
        "same-tokenizer",
        "other-tokenizer",
        "served-name",
        "other-revision",
        "download-dir",
        "other-repo",
        "other-tokenizer-revision",
        "other-code-revision",
        "same-code-revision",
        "implicit-tokenizer-other-revision",
        "implicit-tokenizer-revision-differs-from-model",
        "implicit-tokenizer-same-revision",
    ],
)
def test_use_verified_snapshot_only_rewrites_the_checked_repo(tmp_path, overrides, expected):
    from vllm_omni.engine.stage_init_utils import _use_verified_snapshot

    snapshot = _verified(tmp_path, "v1" if overrides.get("revision") == "v1" else None)
    engine_args = {"model": "org/model", **overrides}

    _use_verified_snapshot(engine_args, None, snapshot)

    for key, value in expected.items():
        assert engine_args.get(key) == (str(tmp_path) if value == "SNAPSHOT" else value)


@pytest.mark.parametrize(
    ("current_revision", "current_download", "expected"),
    [
        ("release", "new", "org/model"),
        ("main", "new", "new"),
        ("main", PermissionError, "org/model"),
    ],
    ids=[
        "other-revision-after-earlier-startup",
        "same-revision-newer-snapshot",
        "same-revision-unverified",
    ],
)
def test_use_verified_snapshot_only_reads_the_current_startup(
    tmp_path, mocker, monkeypatch, current_revision, current_download, expected
):
    from vllm_omni.engine.stage_init_utils import _use_verified_snapshot
    from vllm_omni.entrypoints import omni_base

    snapshots = {name: tmp_path / name for name in ("old", "new")}
    for snapshot in snapshots.values():
        snapshot.mkdir()
    monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
    mocker.patch.object(omni_base, "file_or_path_exists", return_value=False)
    mocker.patch.object(
        omni_base,
        "download_weights_from_hf_specific",
        side_effect=[
            str(snapshots["old"]),
            str(snapshots[current_download]) if isinstance(current_download, str) else current_download,
        ],
    )
    omni_base.omni_snapshot_download("org/model", revision="main")
    _, current = omni_base.omni_snapshot_download("org/model", revision=current_revision)
    engine_args = {"model": "org/model", "revision": "main"}

    _use_verified_snapshot(engine_args, None, current)

    assert engine_args["model"] == str(snapshots.get(expected, expected))


def test_interleaved_startups_each_read_their_own_snapshot(tmp_path, mocker, monkeypatch, hub_requests):
    import concurrent.futures
    import threading

    from transformers import LlamaConfig

    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.engine.stage_init_utils import _use_verified_snapshot
    from vllm_omni.entrypoints import omni_base

    repo_id = "org/interleaved-startups"
    snapshots = {revision: tmp_path / revision for revision in ("main", "release")}
    for snapshot in snapshots.values():
        LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(snapshot)
    monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
    mocker.patch.object(omni_base, "file_or_path_exists", return_value=False)
    both_prefetching = threading.Barrier(2, timeout=30)
    recorded = {"main": threading.Event(), "release": threading.Event()}

    def download(*, revision, **_kwargs):
        both_prefetching.wait()
        if revision == "release":
            assert recorded["main"].wait(30)
        return str(snapshots[revision])

    mocker.patch.object(omni_base, "download_weights_from_hf_specific", side_effect=download)

    def startup(revision):
        _, verified_snapshot = omni_base.omni_snapshot_download(repo_id, revision=revision)
        recorded[revision].set()
        assert all(event.wait(30) for event in recorded.values())
        engine_args = {"model": repo_id, "revision": "main"}
        _use_verified_snapshot(engine_args, None, verified_snapshot)
        hf_config = StageConfigFactory.get_hf_config(
            repo_id, False, revision="main", verified_snapshot=verified_snapshot
        )
        return engine_args["model"], hf_config is not None

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        main_startup = pool.submit(startup, "main")
        release_startup = pool.submit(startup, "release")
        results = {"main": main_startup.result(timeout=60), "release": release_startup.result(timeout=60)}

    assert results == {"main": (str(snapshots["main"]), True), "release": (repo_id, False)}


def test_omni_base_hands_its_snapshot_to_its_engine(tmp_path, mocker):
    from vllm_omni.entrypoints import omni_base

    snapshot = _verified(tmp_path)
    mocker.patch.object(omni_base, "omni_snapshot_download", return_value=("org/model", snapshot))
    create_engine = mocker.patch.object(omni_base.OmniBase, "_create_engine", side_effect=RuntimeError("engine"))

    with pytest.raises(RuntimeError, match="engine"):
        omni_base.OmniBase(model="org/model")

    assert create_engine.call_args.kwargs["verified_snapshot"] is snapshot


@pytest.mark.parametrize(
    "key",
    [
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_ENDPOINT",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "VLLM_USE_MODELSCOPE",
    ],
)
def test_use_verified_snapshot_skips_stage_with_its_own_hub_env(tmp_path, monkeypatch, key):
    from vllm_omni.config.omni_config import OmniStageRuntimeConfig
    from vllm_omni.engine.stage_init_utils import _use_verified_snapshot

    snapshot = _verified(tmp_path)
    stage_config = SimpleNamespace(
        runtime_config=OmniStageRuntimeConfig(env={key: "stage-value", "VLLM_XPU_USE_SAMPLER_KERNEL": "0"})
    )
    monkeypatch.delenv(key, raising=False)
    own_env = {"model": "org/model"}
    _use_verified_snapshot(own_env, stage_config, snapshot)
    monkeypatch.setenv(key, "stage-value")
    same_env = {"model": "org/model"}
    _use_verified_snapshot(same_env, stage_config, snapshot)

    assert own_env["model"] == "org/model"
    assert same_env["model"] == str(tmp_path)


def test_use_verified_snapshot_ignores_unrelated_stage_env(tmp_path):
    from vllm_omni.config.omni_config import OmniStageRuntimeConfig
    from vllm_omni.engine.stage_init_utils import _use_verified_snapshot

    engine_args = {"model": "org/model"}

    _use_verified_snapshot(
        engine_args,
        SimpleNamespace(runtime_config=OmniStageRuntimeConfig(env={"VLLM_XPU_USE_SAMPLER_KERNEL": "0"})),
        _verified(tmp_path),
    )

    assert engine_args["model"] == str(tmp_path)


def test_use_verified_snapshot_skips_deleted_snapshot(tmp_path):
    from vllm_omni.engine.stage_init_utils import _use_verified_snapshot

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    verified_snapshot = _verified(snapshot)
    snapshot.rmdir()
    engine_args = {"model": "org/model"}

    _use_verified_snapshot(engine_args, None, verified_snapshot)

    assert engine_args == {"model": "org/model"}


@pytest.mark.parametrize("damage", ["removed-config", "missing-blob"])
def test_use_verified_snapshot_skips_partially_removed_snapshot(tmp_path, damage):
    from vllm_omni.engine.stage_init_utils import _use_verified_snapshot

    blobs = tmp_path / "blobs"
    snapshot = tmp_path / "snapshots" / "abc123"
    (snapshot / "tokenizer").mkdir(parents=True)
    blobs.mkdir()
    for name in ("config.json", "model.safetensors", "tokenizer/tokenizer.json"):
        blob = blobs / name.replace("/", "-")
        blob.write_text("{}")
        (snapshot / name).symlink_to(blob)
    verified_snapshot = _verified(snapshot)
    assert verified_snapshot.local_path("org/model", None) == str(snapshot)
    if damage == "removed-config":
        (snapshot / "config.json").unlink()
    else:
        (blobs / "tokenizer-tokenizer.json").unlink()
    engine_args = {"model": "org/model"}

    _use_verified_snapshot(engine_args, None, verified_snapshot)

    assert engine_args == {"model": "org/model"}
    assert verified_snapshot.local_path("org/model", None) is None


def test_get_hf_config_reads_verified_snapshot_without_hub(tmp_path, hub_requests):
    from transformers import LlamaConfig

    from vllm_omni.config.config_factory import StageConfigFactory

    repo_id = "org/tiny-llama-verified-config"
    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)

    hf_config = StageConfigFactory.get_hf_config(repo_id, False, verified_snapshot=_verified(tmp_path, repo_id=repo_id))

    assert hub_requests == []
    assert hf_config is not None and hf_config.model_type == "llama"


@pytest.mark.parametrize("revision", [None, "release"])
def test_get_top_level_hf_config_reads_verified_snapshot_without_hub(tmp_path, hub_requests, revision):
    from vllm_omni.config.config_factory import StageConfigFactory

    repo_id = "org/tiny-omni-verified-config"
    Qwen3OmniMoeConfig(enable_audio_output=False).save_pretrained(tmp_path)

    top_config = StageConfigFactory.get_top_level_hf_config(
        repo_id, False, revision=revision, verified_snapshot=_verified(tmp_path, revision, repo_id=repo_id)
    )

    assert hub_requests == []
    assert isinstance(top_config, Qwen3OmniMoeConfig)
    assert top_config.enable_audio_output is False


@pytest.mark.parametrize("revision", [None, "release"])
def test_omni_snapshot_download_returns_verified_snapshot(tmp_path, mocker, monkeypatch, revision):
    from vllm_omni.entrypoints import omni_base

    monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
    mocker.patch.object(omni_base, "file_or_path_exists", return_value=False)
    mocker.patch.object(omni_base, "download_weights_from_hf_specific", return_value=str(tmp_path))

    model, verified_snapshot = omni_base.omni_snapshot_download("org/model", revision=revision)

    assert model == "org/model"
    assert verified_snapshot is not None
    assert verified_snapshot.local_path("org/model", revision) == str(tmp_path)
    assert verified_snapshot.local_path("org/model", "other") is None
    assert verified_snapshot.local_path("org/other", revision) is None


def test_omni_snapshot_download_skips_snapshot_after_permission_error(mocker, monkeypatch):
    from vllm_omni.entrypoints import omni_base

    monkeypatch.delenv("VLLM_USE_MODELSCOPE", raising=False)
    mocker.patch.object(omni_base, "file_or_path_exists", return_value=False)
    mocker.patch.object(omni_base, "download_weights_from_hf_specific", side_effect=PermissionError)

    assert omni_base.omni_snapshot_download("org/model") == ("org/model", None)
