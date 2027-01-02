# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Selector propagation, argument admission and process ownership (RFC 01-2)."""

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConfigError

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def clean_prompt_cache_environment(monkeypatch):
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", raising=False)
    monkeypatch.delenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE", raising=False)


@pytest.mark.parametrize(
    ("setting", "value", "guidance"),
    [
        ("diffusion_offload_config", {}, "requires 'mode'"),
        ("additional_config", {"minimax_h3_file_backed_offload": True}, "requires --weight-backend legacy"),
        ("enable_submodule_offload", True, "enable_submodule_offload"),
        ("dlo_host_registration_limit_gib", 1.0, "--diffusion-host-registration-limit-gib"),
        ("host_weight_runtime_mode", "preferred", "remove --host-weight-runtime-mode"),
        ("host_weight_runtime_root", "/tmp/host-weights", "remove --host-weight-runtime-mode"),
    ],
)
def test_unified_rejects_obsolete_legacy_controls_with_migration_guidance(setting, value, guidance):
    with pytest.raises(ConfigError) as error:
        OmniDiffusionConfig(weight_backend="unified", **{setting: value})
    assert guidance in str(error.value)


@pytest.mark.parametrize(
    "setting", ["enable_cpu_offload", "enable_layerwise_offload", "enable_distributed_layerwise_offload"]
)
def test_unified_translates_legacy_enablement(setting):
    config = OmniDiffusionConfig(weight_backend="unified", **{setting: True})
    from vllm_omni.diffusion.weight_management.policy import cached_policy

    assert cached_policy(config).origin.kind == "legacy"


@pytest.mark.parametrize("projected", [False, True], ids=["direct", "projection"])
@pytest.mark.parametrize(("limit", "accepted"), [(0, True), ("0", True), (1, False), ("1", False)])
def test_unified_normalizes_registration_limit_before_admission(projected, limit, accepted):
    from vllm_omni.config.omni_config import _DiffusionConfigProjection

    factory = _DiffusionConfigProjection.from_kwargs if projected else OmniDiffusionConfig
    options = {"weight_backend": "unified", "dlo_host_registration_limit_gib": limit}
    if accepted:
        config = factory(**options)
        assert config.dlo_host_registration_limit_gib == 0.0
    else:
        with pytest.raises(ConfigError, match="--dlo-host-registration-limit-gib is not used"):
            factory(**options)


@pytest.mark.parametrize("setting", ["OMNI_DIFFUSION_PROMPT_EMBED_CACHE", "OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE"])
@pytest.mark.parametrize("value", ["", "0", "1"])
def test_unified_folds_valid_prompt_cache_environment(monkeypatch, setting, value):
    monkeypatch.setenv(setting, value)
    valid = value == "1" or (setting == "OMNI_DIFFUSION_PROMPT_EMBED_CACHE" and value == "0")
    if valid:
        config = OmniDiffusionConfig(weight_backend="unified")
        if setting.endswith("_SIZE"):
            assert config.prompt_embed_cache_size == 1
        else:
            assert config.enable_prompt_embed_cache is (value == "1")
    else:
        with pytest.raises(ConfigError, match=setting):
            OmniDiffusionConfig(weight_backend="unified")


@pytest.mark.parametrize("value", [None, "legacy", "unified"])
def test_parse_and_config_defaults(value):
    from vllm_omni.diffusion.weight_management.startup import WeightBackend, is_unified, parse_weight_backend

    expected = WeightBackend.UNIFIED if value == "unified" else WeightBackend.LEGACY
    assert parse_weight_backend(value) is expected
    config = OmniDiffusionConfig(weight_backend=value)
    assert config.weight_backend == expected.value
    assert is_unified(config) is (expected is WeightBackend.UNIFIED)
    assert not is_unified(object())


@pytest.mark.parametrize("value", ["", "invalid", "UNIFIED", 1, True, [], {}])
def test_invalid_selector(value):
    from vllm_omni.diffusion.weight_management.startup import parse_weight_backend

    with pytest.raises(ConfigError, match="weight_backend"):
        parse_weight_backend(value)
    with pytest.raises(ConfigError, match="weight_backend"):
        OmniDiffusionConfig(weight_backend=value)


def test_process_owners_share_value_and_reject_conflicts():
    from vllm_omni.diffusion.weight_management.startup import (
        WeightBackend,
        clear_process_weight_backend,
        process_weight_backend,
        set_process_weight_backend,
    )

    first, second, conflicting = [SimpleNamespace(stage_id=index) for index in range(3)]
    try:
        assert process_weight_backend() is WeightBackend.LEGACY
        set_process_weight_backend(WeightBackend.UNIFIED, owner=first)
        set_process_weight_backend(WeightBackend.UNIFIED, owner=first)
        set_process_weight_backend(WeightBackend.UNIFIED, owner=second)
        with pytest.raises(ConfigError) as error:
            set_process_weight_backend(WeightBackend.LEGACY, owner=conflicting)
        assert "stage 0" in str(error.value) and "stage 2" in str(error.value)
        assert "legacy" in str(error.value) and "unified" in str(error.value)
        clear_process_weight_backend(owner=conflicting)
        clear_process_weight_backend(owner=first)
        clear_process_weight_backend(owner=first)
        assert process_weight_backend() is WeightBackend.UNIFIED
        clear_process_weight_backend(owner=second)
        assert process_weight_backend() is WeightBackend.LEGACY
        set_process_weight_backend(WeightBackend.LEGACY, owner=first)
        with pytest.raises(ConfigError):
            set_process_weight_backend(WeightBackend.UNIFIED, owner=conflicting)
    finally:
        for owner in (first, second, conflicting):
            clear_process_weight_backend(owner=owner)


@pytest.mark.parametrize("value", [None, "legacy", "unified"])
def test_python_propagation(tmp_path, value):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.engine.arg_utils import OrchestratorArgs

    args = OrchestratorArgs(weight_backend=value)
    stage = StageConfigFactory.create_default_diffusion(
        {"model": str(tmp_path), "weight_backend": args.weight_backend}
    )[0]
    config = OmniDiffusionConfig.from_kwargs(**dict(stage["engine_args"]))
    assert config.weight_backend == (value or "legacy")


@pytest.mark.parametrize("value", [None, "legacy", "unified"])
def test_cli_propagation(value):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.entrypoints.cli.serve import OmniServeCommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    argv = ["serve", "test-model", "--omni"]
    if value is not None:
        argv += ["--weight-backend", value]
    args = parser.parse_args(argv)
    assert args.weight_backend == value
    stage = StageConfigFactory.create_default_diffusion(args.get_explicit_kwargs_dict())[0]
    config = OmniDiffusionConfig.from_kwargs(**dict(stage["engine_args"]))
    assert config.weight_backend == (value or "legacy")


@pytest.mark.parametrize("value", ["legacy", "unified"])
def test_yaml_propagation_and_cli_precedence(tmp_path, value):
    from vllm_omni.config.omni_config import (
        VllmOmniConfig,
        VllmOmniDiffusionStageConfig,
        extract_diffusion_stage_config_kwargs,
    )
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config

    deploy = tmp_path / "weight-backend.yaml"
    deploy.write_text(f"pipeline: dreamzero\nstages:\n  - stage_id: 0\n    weight_backend: {value}\n")
    pipeline = resolve_pipeline_config("dreamzero")
    config = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=str(deploy))
    stage = config.stage_by_id(0)
    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.diffusion_config.weight_backend == value
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    engine_args = build_engine_args_dict_from_omni_stage_config(stage, model=str(tmp_path))
    diffusion_kwargs = extract_diffusion_stage_config_kwargs(
        engine_args, stage_id=stage.stage_id, include_engine_adapter_metadata=True
    )
    assert OmniDiffusionConfig.from_kwargs(**diffusion_kwargs).weight_backend == value
    override = "legacy" if value == "unified" else "unified"
    config = VllmOmniConfig.from_pipeline_config(
        pipeline, deploy_config_path=str(deploy), cli_overrides={"weight_backend": override}
    )
    stage = config.stage_by_id(0)
    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert stage.diffusion_config.weight_backend == override


def test_unified_rejects_legacy_policy_config_from_kwargs():
    with pytest.raises(ConfigError, match="requires 'mode'"):
        OmniDiffusionConfig.from_kwargs(weight_backend="unified", diffusion_offload_config={})


@pytest.fixture
def worker_environment(monkeypatch):
    from vllm_omni.diffusion.weight_management.startup import process_weight_backend
    from vllm_omni.diffusion.worker import diffusion_worker as module

    seen = []

    def runner(**kwargs):
        seen.append(process_weight_backend())
        return SimpleNamespace(offload_backend=None, kv_transfer_manager=None)

    monkeypatch.setattr(module.DiffusionWorker, "init_device", lambda self: None)
    monkeypatch.setattr(module.DiffusionWorker, "_create_profiler", lambda self: None)
    monkeypatch.setattr(module.DiffusionWorker, "init_lora_manager", lambda self: None)
    monkeypatch.setattr("vllm_omni.diffusion.diffusion_engine.resolve_obj_by_qualname", lambda name: runner)
    monkeypatch.setattr(module, "destroy_distributed_env", lambda: None)
    return module, seen


def _worker_config(backend="unified"):
    return OmniDiffusionConfig(
        stage_id=1,
        weight_backend=backend,
        diffusion_model_runner_cls="test.Runner",
        diffusion_load_format="default",
    )


@pytest.mark.parametrize("backend", ["legacy", "unified"])
def test_worker_sets_selector_before_runner_and_clears_on_shutdown(worker_environment, backend):
    from vllm_omni.diffusion.weight_management.startup import WeightBackend, process_weight_backend

    module, seen = worker_environment
    worker = module.DiffusionWorker(0, 0, _worker_config(backend), skip_load_model=True)
    try:
        assert seen == [WeightBackend(backend)]
        assert process_weight_backend() is WeightBackend(backend)
    finally:
        worker.shutdown()
    worker.shutdown()
    assert process_weight_backend() is WeightBackend.LEGACY


@pytest.mark.parametrize("phase", ["init_device", "runner", "load_model"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_failed_worker_initialization_releases_selector(worker_environment, monkeypatch, phase, error_type):
    from vllm_omni.diffusion.weight_management.startup import WeightBackend, process_weight_backend

    module, _ = worker_environment
    original = error_type("initialization failed")

    def fail(*args, **kwargs):
        assert process_weight_backend() is WeightBackend.UNIFIED
        raise original

    if phase == "runner":
        monkeypatch.setattr("vllm_omni.diffusion.diffusion_engine.resolve_obj_by_qualname", fail)
    else:
        monkeypatch.setattr(module.DiffusionWorker, phase, fail)
    with pytest.raises(error_type) as error:
        module.DiffusionWorker(0, 0, _worker_config())
    assert error.value is original
    assert process_weight_backend() is WeightBackend.LEGACY


@pytest.mark.parametrize("phase", ["offload", "distributed", "lora"])
def test_shutdown_failure_still_releases_selector(worker_environment, monkeypatch, phase):
    from vllm_omni.diffusion.weight_management.startup import WeightBackend, process_weight_backend

    module, _ = worker_environment
    worker = module.DiffusionWorker(0, 0, _worker_config(), skip_load_model=True)

    error_type = RuntimeError if phase == "lora" else KeyboardInterrupt

    def fail():
        raise error_type("cleanup failed")

    if phase == "offload":
        worker.model_runner.offload_backend = SimpleNamespace(shutdown=fail)
    elif phase == "lora":
        worker.lora_manager = SimpleNamespace(close=fail)
    else:
        monkeypatch.setattr(module, "destroy_distributed_env", fail)
    with pytest.raises(error_type, match="cleanup failed"):
        worker.shutdown()
    assert process_weight_backend() is WeightBackend.LEGACY


@pytest.mark.parametrize(
    "setting", ["enable_cpu_offload", "enable_layerwise_offload", "enable_distributed_layerwise_offload"]
)
def test_legacy_keeps_offload_flags_and_accepts_prompt_cache_env(monkeypatch, setting):
    monkeypatch.setenv("OMNI_DIFFUSION_PROMPT_EMBED_CACHE", "1")
    config = OmniDiffusionConfig(**{setting: True})
    assert config.weight_backend == "legacy"
    assert getattr(config, setting) is True


def test_failed_worker_does_not_clear_another_owner(worker_environment, monkeypatch):
    from vllm_omni.diffusion.weight_management.startup import WeightBackend, process_weight_backend

    module, _ = worker_environment
    first = module.DiffusionWorker(0, 0, _worker_config(), skip_load_model=True)
    destroyed = []
    monkeypatch.setattr(module, "destroy_distributed_env", lambda: destroyed.append(True))

    def unexpected_init_device(self):
        pytest.fail("a conflicting worker must be rejected before device initialization")

    monkeypatch.setattr(module.DiffusionWorker, "init_device", unexpected_init_device)
    try:
        with pytest.raises(ConfigError):
            module.DiffusionWorker(0, 0, _worker_config("legacy"), skip_load_model=True)
        assert destroyed == []
        assert process_weight_backend() is WeightBackend.UNIFIED
    finally:
        first.shutdown()
    assert process_weight_backend() is WeightBackend.LEGACY


def test_unified_skips_legacy_flag_materialization(monkeypatch):
    from vllm_omni.diffusion.offloader import config as offload_config

    def fail(config):
        raise AssertionError("unified must not materialize legacy offload flags")

    monkeypatch.setattr(offload_config, "materialize_legacy_offload_flags", fail)
    config = OmniDiffusionConfig(weight_backend="unified", diffusion_compile_granularity="full")
    assert config.diffusion_compile_granularity == "full"
    assert config.enable_cpu_offload is False


def test_yaml_rejects_legacy_policy_before_parsing(tmp_path):
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config

    deploy = tmp_path / "unified-offload.yaml"
    deploy.write_text(
        "pipeline: dreamzero\nstages:\n  - stage_id: 0\n    weight_backend: unified\n    diffusion_offload_config: {}\n"
    )
    with pytest.raises(ConfigError, match="requires 'mode'"):
        VllmOmniConfig.from_pipeline_config(resolve_pipeline_config("dreamzero"), deploy_config_path=str(deploy))


def test_package_root_exports_weight_backend():
    from vllm_omni.diffusion.weight_management import WeightBackend

    assert WeightBackend.LEGACY.value == "legacy"
    assert WeightBackend.UNIFIED.value == "unified"


@pytest.mark.parametrize("projected", [False, True], ids=["direct", "projection"])
def test_unified_normalizes_boolean_strings(projected):
    from vllm_omni.config.omni_config import _DiffusionConfigProjection

    factory = _DiffusionConfigProjection.from_kwargs if projected else OmniDiffusionConfig
    accepted = factory(weight_backend="unified", enable_cpu_offload="false", enable_prompt_embed_cache="0")
    assert accepted.enable_cpu_offload is False
    assert accepted.enable_prompt_embed_cache is False
    translated = factory(weight_backend="unified", enable_cpu_offload="true")
    assert translated.enable_cpu_offload is True


def test_failed_second_worker_in_init_device_preserves_first_worker_groups(worker_environment, monkeypatch):
    from vllm_omni.diffusion.weight_management.startup import WeightBackend, process_weight_backend

    module, _ = worker_environment
    first = module.DiffusionWorker(0, 0, _worker_config("unified"), skip_load_model=True)
    destroyed = []
    monkeypatch.setattr(module, "destroy_distributed_env", lambda: destroyed.append(True))

    def fail_init_device(self):
        raise RuntimeError("model parallel state must be empty")

    monkeypatch.setattr(module.DiffusionWorker, "init_device", fail_init_device)
    try:
        with pytest.raises(RuntimeError, match="model parallel state must be empty"):
            module.DiffusionWorker(0, 0, _worker_config("unified"), skip_load_model=True)
        assert destroyed == []
        assert process_weight_backend() is WeightBackend.UNIFIED
    finally:
        first.shutdown()
    assert process_weight_backend() is WeightBackend.LEGACY


def test_unclosed_owner_released_on_gc():
    import gc

    from vllm_omni.diffusion.weight_management.startup import (
        WeightBackend,
        process_weight_backend,
        set_process_weight_backend,
    )

    class _Owner:
        stage_id = 7

    owner = _Owner()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    assert process_weight_backend() is WeightBackend.UNIFIED
    del owner
    gc.collect()
    assert process_weight_backend() is WeightBackend.LEGACY


@pytest.mark.parametrize("phase", ["init_device", "after_parallel", "load_model"])
def test_first_worker_failure_preserves_callers_group(worker_environment, monkeypatch, tmp_path, phase):
    import torch
    import torch.distributed as dist

    module, _ = worker_environment
    parallel_groups: list[str] = []
    monkeypatch.setattr(module, "model_parallel_is_initialized", lambda: bool(parallel_groups))
    monkeypatch.setattr(module, "destroy_model_parallel", parallel_groups.clear)
    dist.init_process_group("gloo", init_method=(tmp_path / "world").as_uri(), rank=0, world_size=1)
    try:

        def fail(self, **kwargs):
            if phase == "after_parallel":
                parallel_groups.append("worker")
            raise RuntimeError("worker failed")

        monkeypatch.setattr(module.DiffusionWorker, "init_device" if phase == "after_parallel" else phase, fail)
        monkeypatch.setattr(module, "destroy_distributed_env", dist.destroy_process_group)
        with pytest.raises(RuntimeError, match="worker failed"):
            module.DiffusionWorker(0, 0, _worker_config())
        assert not parallel_groups
        dist.all_reduce(torch.ones(1))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("failure", [None, "init_device", "load_model"])
def test_worker_releases_new_coordinators_on_borrowed_world(worker_environment, monkeypatch, tmp_path, failure):
    import torch
    import torch.distributed as dist
    from vllm.distributed import parallel_state as vllm_state

    from vllm_omni.diffusion.distributed import parallel_state

    module, _ = worker_environment

    def init_device(self):
        parallel_state.init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")
        dist.get_backend(parallel_state.get_world_group().device_group)
        if failure == "init_device":
            raise RuntimeError("after world setup")

    monkeypatch.setattr(module.DiffusionWorker, "init_device", init_device)

    def fail_load(self, **kwargs):
        raise RuntimeError("after world setup")

    monkeypatch.setattr(module.DiffusionWorker, "load_model", fail_load)
    for cycle in range(2):
        dist.init_process_group("gloo", init_method=(tmp_path / str(cycle)).as_uri(), rank=0, world_size=1)
        try:
            if failure:
                with pytest.raises(RuntimeError, match="after world setup"):
                    module.DiffusionWorker(0, 0, _worker_config())
            else:
                module.DiffusionWorker(0, 0, _worker_config(), skip_load_model=True).shutdown()
            assert parallel_state._WORLD is None
            assert vllm_state._WORLD is None
            dist.all_reduce(torch.ones(1))
        finally:
            dist.destroy_process_group()


def test_invalid_additional_config_reports_mapping_error():
    with pytest.raises(TypeError, match="additional_config must be a mapping"):
        OmniDiffusionConfig(weight_backend="unified", additional_config=[1])
