# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import fields

import pytest

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig, extract_diffusion_stage_config_kwargs
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import (
    DeployConfig,
    StageConfig,
    StageDeployConfig,
    StageType,
    _apply_platform_overrides,
    _parse_stage_deploy,
    build_stage_runtime_overrides,
    merge_pipeline_deploy,
)
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.engine.arg_utils import OmniEngineArgs, OrchestratorArgs

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

POLICY = {"components": {"dit": {"mode": "layer"}}}
OTHER = {"components": {"vae": {"mode": "module"}}}


@pytest.mark.parametrize("higher", [{"diffusion_offload": "none"}, {"diffusion_offload_policy": OTHER}])
@pytest.mark.parametrize("lower", [{"diffusion_offload": "module"}, {"diffusion_offload_policy": POLICY}])
def test_legacy_projection_replaces_whole_policy(lower, higher):
    stage = StageConfig(
        stage_id=0,
        model_stage="diffusion",
        stage_type=StageType.DIFFUSION,
        yaml_engine_args={**lower, "cache_config": {"a": 1}},
        runtime_overrides={**higher, "cache_config": {"b": 2}},
    )
    engine = stage.to_omegaconf().engine_args
    assert {key: engine[key] for key in ("diffusion_offload", "diffusion_offload_policy") if key in engine} == higher
    assert engine.cache_config == {"a": 1, "b": 2}


def test_stage_yaml_engine_args_replace_top_level_policy():
    stage = _parse_stage_deploy(
        {"stage_id": 0, "diffusion_offload": "module", "engine_args": {"diffusion_offload_policy": OTHER}}
    )
    assert stage.diffusion_offload is None
    assert stage.diffusion_offload_policy == OTHER


def test_stage_scoped_choice_supersedes_global_choice():
    assert build_stage_runtime_overrides(
        1,
        {"diffusion_offload": "module", "stage_1_diffusion_offload_policy": OTHER},
    ) == {"diffusion_offload_policy": OTHER}


@pytest.mark.parametrize("higher", [{"diffusion_offload": "none"}, {"diffusion_offload_policy": OTHER}])
def test_platform_overrides_replace_typed_stage_policy(higher):
    deploy = DeployConfig(
        stages=[StageDeployConfig(stage_id=0, diffusion_offload_policy=POLICY)],
        platforms={"cuda": {"stages": [{"stage_id": 0, "engine_args": higher}]}},
    )
    stage = _apply_platform_overrides(deploy, "cuda").stages[0]
    assert stage.diffusion_offload == higher.get("diffusion_offload")
    assert stage.diffusion_offload_policy == higher.get("diffusion_offload_policy")


@pytest.mark.parametrize("via_platform", [False, True])
@pytest.mark.parametrize("lower", [{"diffusion_offload": "module"}, {"diffusion_offload_policy": POLICY}])
def test_higher_policy_replaces_legacy_extras_in_both_projections(via_platform, lower):
    source = {"stage_id": 0, "weight_backend": "unified", "engine_extras": lower}
    higher = {"diffusion_offload": "none"}
    if not via_platform:
        source["engine_args"] = higher
    deploy = DeployConfig(stages=[_parse_stage_deploy(source)])
    if via_platform:
        deploy.platforms = {"cuda": {"stages": [{"stage_id": 0, "engine_args": higher}]}}
        _apply_platform_overrides(deploy, "cuda")
    pipeline = resolve_pipeline_config("dreamzero")
    config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    stage = config.stage_by_id(0).diffusion_config
    assert stage.diffusion_offload == "none"
    assert stage.diffusion_offload_policy is None
    legacy = merge_pipeline_deploy(pipeline, deploy)[0].to_omegaconf().engine_args
    assert legacy.diffusion_offload == "none"
    assert legacy.get("diffusion_offload_policy") is None


@pytest.mark.parametrize("route", ["typed", "flat", "platform_extras"])
@pytest.mark.parametrize("lower", [{"diffusion_offload": "module"}, {"diffusion_offload_policy": POLICY}])
def test_promoted_extras_preserve_whole_raw_policy_documents(route, lower):
    from copy import deepcopy

    higher = {"diffusion_offload_policy": OTHER}
    before = deepcopy((lower, higher))
    if route == "typed":
        stage = StageDeployConfig(stage_id=0, engine_extras=lower, **higher)
    elif route == "flat":
        stage = _parse_stage_deploy({"stage_id": 0, "engine_extras": lower, **higher})
    else:
        stage = StageDeployConfig(stage_id=0, **lower)
    deploy = DeployConfig(stages=[stage])
    if route == "platform_extras":
        deploy.platforms = {"cuda": {"stages": [{"stage_id": 0, "engine_extras": higher}]}}
        _apply_platform_overrides(deploy, "cuda")
    engine = merge_pipeline_deploy(resolve_pipeline_config("dreamzero"), deploy)[0].to_omegaconf().engine_args
    assert engine.get("diffusion_offload") is None
    assert engine.diffusion_offload_policy == OTHER
    assert (lower, higher) == before


@pytest.mark.parametrize(
    "flat,nested,expected",
    [
        ({"diffusion_offload": "module"}, {"diffusion_offload": None}, {"diffusion_offload": "module"}),
        ({}, {"diffusion_offload_policy": None}, {"diffusion_offload_policy": POLICY}),
        ({}, {"diffusion_offload": None}, {"diffusion_offload_policy": POLICY}),
    ],
)
def test_policy_extras_keep_null_source_semantics(flat, nested, expected):
    stage = _parse_stage_deploy(
        {"stage_id": 0, "engine_extras": {"diffusion_offload_policy": POLICY}, **flat, "engine_args": nested}
    )
    assert stage.diffusion_offload == expected.get("diffusion_offload")
    assert stage.diffusion_offload_policy == expected.get("diffusion_offload_policy")


@pytest.mark.parametrize("route", ["typed", "nested", "platform_extras"])
def test_same_source_extras_pair_stays_invalid(route):
    pair = {"diffusion_offload": "module", "diffusion_offload_policy": POLICY}
    with pytest.raises(ConfigError, match="mutually exclusive within one config source"):
        if route == "typed":
            StageDeployConfig(stage_id=0, engine_extras=pair)
        elif route == "nested":
            _parse_stage_deploy({"stage_id": 0, "engine_extras": pair, "engine_args": {"diffusion_offload": "none"}})
        else:
            deploy = DeployConfig(
                stages=[StageDeployConfig(stage_id=0)],
                platforms={"cuda": {"stages": [{"stage_id": 0, "engine_extras": pair}]}},
            )
            _apply_platform_overrides(deploy, "cuda")


@pytest.fixture(scope="module")
def serve_parser():
    from vllm_omni.entrypoints.cli.serve import OmniServeCommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    return parser


def test_cli_defaults_keep_upstream_rank_out_of_diffusion_overrides(serve_parser, tmp_path):
    args = serve_parser.parse_args(["serve", str(tmp_path), "--omni"])
    assert args.diffusion_max_lora_rank is None
    assert args.pin_cpu_memory is None
    assert args.host_registration_limit_gib is None
    assert args.diffusion_offload_policy is None
    assert "max_lora_rank" not in args.get_explicit_kwargs_dict()
    assert "diffusion_max_lora_rank" not in args.get_explicit_kwargs_dict()
    args.model = args.model_tag

    default_rank = next(f.default for f in fields(OmniEngineArgs) if f.name == "max_lora_rank")
    assert OmniEngineArgs.from_cli_args(args).max_lora_rank == default_rank


@pytest.mark.parametrize(
    "flag,dest", [("--max-lora-rank", "max_lora_rank"), ("--diffusion-max-lora-rank", "diffusion_max_lora_rank")]
)
def test_rank_cli_preserves_explicit_source(serve_parser, flag, dest, tmp_path):
    args = serve_parser.parse_args(["serve", str(tmp_path), "--omni", flag, "64"])
    explicit = args.get_explicit_kwargs_dict()
    assert explicit[dest] == 64
    assert ({"max_lora_rank", "diffusion_max_lora_rank"} - {dest}).isdisjoint(explicit)
    args.model = args.model_tag
    assert OmniEngineArgs.from_cli_args(args).max_lora_rank == 64


def cli_projections(parser, path, *options, backend_flag="--weight-backend"):
    args = parser.parse_args(["serve", str(path), "--omni", backend_flag, "unified", *options])
    explicit = args.get_explicit_kwargs_dict()
    names = {f.name for f in fields(OrchestratorArgs)}
    orchestrator = OrchestratorArgs(**{key: value for key, value in explicit.items() if key in names})
    args.model = args.model_tag
    engine_args = OmniEngineArgs.from_cli_args(args)
    stage = StageConfigFactory.create_default_diffusion(explicit)[0]
    runtime = OmniDiffusionConfig.from_kwargs(**dict(stage["engine_args"]))
    return orchestrator, engine_args, stage["engine_args"], runtime


@pytest.mark.parametrize(
    "preset,backend_flag,pin",
    [
        ("module", "--weight-backend", True),
        ("module", "--weight_backend", False),
        ("none", "--weight-backend", False),
        ("none", "--weight_backend", True),
    ],
)
def test_cli_to_stage_to_terminal_preserves_pin_and_basic_policy(serve_parser, preset, backend_flag, pin, tmp_path):
    flag = "--pin-cpu-memory" if pin else "--no-pin-cpu-memory"
    orchestrator, engine_args, _, runtime = cli_projections(
        serve_parser,
        tmp_path,
        "--diffusion-offload",
        preset,
        flag,
        "--diffusion-host-registration-limit-gib",
        "0",
        backend_flag=backend_flag,
    )
    assert orchestrator.pin_cpu_memory is pin
    assert engine_args.pin_cpu_memory is pin
    assert engine_args.diffusion_offload == runtime.diffusion_offload == preset
    assert runtime.weight_backend == "unified" and runtime.pin_cpu_memory is pin
    assert runtime.host_registration_limit_gib == 0
    assert runtime.max_lora_rank is None


@pytest.mark.parametrize(
    "option",
    [
        {"diffusion_offload": "module"},
        {"diffusion_offload_policy": {"components": {"dit": {"mode": "layer"}, "vae": None}}},
    ],
    ids=["preset", "custom"],
)
def test_same_policy_through_cli_python_and_yaml(serve_parser, tmp_path, option):
    import yaml

    from vllm_omni.diffusion.weight_management.policy import cached_policy
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    direct = OmniDiffusionConfig(weight_backend="unified", **option)
    if "diffusion_offload_policy" in option:
        raw = json.dumps(option["diffusion_offload_policy"])
        orchestrator, engine, stage_args, cli = cli_projections(
            serve_parser, tmp_path, "--diffusion-offload-policy", raw
        )
        assert orchestrator.diffusion_offload_policy == engine.diffusion_offload_policy == raw
        assert stage_args["diffusion_offload_policy"] == cli.diffusion_offload_policy == raw
    else:
        _, _, _, cli = cli_projections(serve_parser, tmp_path, "--diffusion-offload", option["diffusion_offload"])
    deploy = tmp_path / "policy.yaml"
    stage_config = {"stage_id": 0, "weight_backend": "unified", **option}
    deploy.write_text(yaml.safe_dump({"pipeline": "dreamzero", "stages": [stage_config]}))
    config = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config("dreamzero"), deploy_config_path=str(deploy))
    stage = config.stage_by_id(0)
    args = build_engine_args_dict_from_omni_stage_config(stage, model=str(tmp_path))
    kwargs = extract_diffusion_stage_config_kwargs(args, stage_id=0, include_engine_adapter_metadata=True)
    projected = OmniDiffusionConfig.from_kwargs(**kwargs)
    assert cached_policy(direct) == cached_policy(cli) == cached_policy(projected)
    assert projected.diffusion_offload == option.get("diffusion_offload") and not projected.enable_cpu_offload
    assert projected.diffusion_offload_policy == option.get("diffusion_offload_policy")
    assert "_offload_policy" not in kwargs


def test_structured_projection_clears_yaml_custom_policy(tmp_path):
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    config = VllmOmniConfig.from_pipeline_config(
        resolve_pipeline_config("dreamzero"),
        user_deploy_config=DeployConfig(
            stages=[StageDeployConfig(stage_id=0, weight_backend="unified", diffusion_offload_policy=POLICY)]
        ),
        cli_overrides={"stage_0_diffusion_offload": "none", "stage_0_pin_cpu_memory": False},
    )
    stage = config.stage_by_id(0)
    assert stage.diffusion_config.diffusion_offload == "none"
    assert stage.diffusion_config.diffusion_offload_policy is None
    args = build_engine_args_dict_from_omni_stage_config(stage, model=str(tmp_path))
    runtime = OmniDiffusionConfig.from_kwargs(
        **extract_diffusion_stage_config_kwargs(args, stage_id=0, include_engine_adapter_metadata=True)
    )
    assert runtime.diffusion_offload == "none" and runtime.pin_cpu_memory is False


def test_mixed_pipeline_preserves_existing_ar_rank_ownership():
    pipeline = resolve_pipeline_config("bagel")
    with pytest.raises(ValueError, match="set vLLM LoRA argument"):
        VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides={"max_lora_rank": 64})
    config = VllmOmniConfig.from_pipeline_config(
        pipeline, cli_overrides={"stage_0_enable_lora": True, "stage_0_max_lora_rank": 64}
    )
    assert config.stage_by_id(0).lora_config.max_lora_rank == 64
    assert config.stage_by_id(1).diffusion_config.max_lora_rank is None


@pytest.mark.parametrize("rank_key", ["diffusion_max_lora_rank", "stage_1_max_lora_rank"])
def test_mixed_pipeline_diffusion_rank_reaches_only_its_stage(rank_key):
    pipeline = resolve_pipeline_config("bagel")
    baseline = VllmOmniConfig.from_pipeline_config(pipeline)
    config = VllmOmniConfig.from_pipeline_config(
        pipeline,
        cli_overrides={rank_key: 64, "stage_1_weight_backend": "unified"},
    )
    assert config.stage_by_id(1).diffusion_config.max_lora_rank == 64
    assert config.stage_by_id(0).lora_config == baseline.stage_by_id(0).lora_config


def test_raw_policy_fields_survive_worker_serialization(tmp_path):
    from multiprocessing.reduction import ForkingPickler

    raw = {
        "diffusion_offload_policy": POLICY,
        "host_registration_limit_gib": 0.5,
        "max_lora_rank": 64,
        "pin_cpu_memory": False,
    }
    for config in (
        StageDeployConfig(stage_id=0, **raw),
        OrchestratorArgs(**raw),
        OmniEngineArgs(model=str(tmp_path), **raw),
    ):
        restored = ForkingPickler.loads(ForkingPickler.dumps(config))
        for key, value in raw.items():
            assert getattr(restored, key) == value
        assert "diffusion_max_lora_rank" not in {f.name for f in fields(config)}


@pytest.mark.parametrize("lower", [{"diffusion_offload": "module"}, {"diffusion_offload_policy": POLICY}])
def test_null_policy_overrides_preserve_deployment_choice(lower):
    overlay = {"diffusion_offload": None, "diffusion_offload_policy": None, "pin_cpu_memory": False}
    stage = _parse_stage_deploy({"stage_id": 0, **lower, "engine_args": overlay})
    assert stage.diffusion_offload == lower.get("diffusion_offload")
    assert stage.diffusion_offload_policy == lower.get("diffusion_offload_policy")
    deploy = DeployConfig(stages=[stage], platforms={"cuda": {"stages": [{"stage_id": 0, "engine_args": overlay}]}})
    stage = _apply_platform_overrides(deploy, "cuda").stages[0]
    assert stage.diffusion_offload == lower.get("diffusion_offload")
    assert stage.diffusion_offload_policy == lower.get("diffusion_offload_policy")
