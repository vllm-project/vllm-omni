# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the Omni serve CLI helpers."""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from typing import Any

import pytest
from pytest_mock import MockerFixture
from vllm.v1.engine.utils import EngineZmqAddresses

from vllm_omni import platforms
from vllm_omni.config.omni_config import (
    VllmOmniDiffusionStageConfig,
    normalize_and_validate_diffusion_engine_ingress_kwargs,
)
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.resolver import OmniConfigResolution, resolve_omni_config
from vllm_omni.config.watermarking import WatermarkConfig
from vllm_omni.engine.arg_utils import FRONTEND_ONLY_ID_FILTER
from vllm_omni.engine.stage_engine_startup import StageReplicaResources
from vllm_omni.engine.stage_runtime import StageEngineLaunch
from vllm_omni.entrypoints.cli.serve import (
    OmniServeCommand,
    _parse_stage_id,
    _parse_stage_overrides,
    _parse_watermark_config,
    run_headless,
)
from vllm_omni.entrypoints.omni_base import OmniBase
from vllm_omni.entrypoints.utils import parse_stage_overrides, prepare_stage_config_inputs
from vllm_omni.utils.tracking_parser import TrackingArgumentParser, TrackingNamespace

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass(frozen=True)
class _FakeProcess:
    sentinel: str
    exitcode: int | None
    name: str
    pid: int


@dataclass
class _FakeProcessOwner:
    processes: list[_FakeProcess]


@dataclass
class _FakeStageEngineArgs:
    async_chunk: bool
    enable_sleep_mode: bool


@dataclass
class _FakeStageConfig:
    stage_id: int
    engine_args: _FakeStageEngineArgs


def _resolved(*stages: SimpleNamespace) -> OmniConfigResolution:
    return OmniConfigResolution(config_path="/fake/stages.yaml", stage_configs=tuple(stages))


@pytest.mark.parametrize("stage_value", [False, True])
@pytest.mark.parametrize("flag", [None, "--enable-moe-lora", "--no-enable-moe-lora"])
def test_enable_moe_lora_cli_can_override_stage_opt_in(tmp_path, stage_value, flag) -> None:
    import yaml

    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args
    from vllm_omni.entrypoints.utils import mark_serve_cli_args

    deploy_path = tmp_path / "moe_lora.yaml"
    deploy_path.write_text(
        yaml.safe_dump(
            {
                "pipeline": "hunyuan_image3_dit",
                "stages": [{"stage_id": 0, "enable_moe_lora": stage_value}],
            }
        )
    )
    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="subparser"))
    parsed = parser.parse_args(["serve", "fake-model", "--omni"] + ([flag] if flag else []))
    mark_serve_cli_args(parsed)
    explicit = parsed.get_explicit_kwargs_dict()
    if flag is None:
        assert "enable_moe_lora" not in explicit
    inputs = prepare_stage_config_inputs("fake-model", explicit, trust_remote_code=False, snapshot_model=False)
    pipeline = resolve_pipeline_config("hunyuan_image3_dit")
    assert pipeline is not None
    stage = VllmOmniConfig.from_pipeline_config(
        pipeline,
        deploy_config_path=str(deploy_path),
        cli_overrides=inputs.kwargs,
    ).stage_by_id(0)
    expected = stage_value if flag is None else flag == "--enable-moe-lora"
    assert _project_omni_stage_engine_args(stage)["enable_moe_lora"] is expected


def test_serve_parser_accepts_nested_watermark_config() -> None:
    """Ensure the CLI parses Omni's nested watermark config."""
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(
        ["serve", "fake-model", "--omni", "--watermark-config", '{"modalities":{"audio":{"algorithm":"audioseal"}}}']
    )

    assert args.watermark_config == WatermarkConfig({"audio": {"algorithm": "audioseal"}})
    assert args.get_explicit_kwargs_dict()["watermark_config"] == args.watermark_config


def test_serve_parser_ulysses_a2a_backend_choices_match_config() -> None:
    """The CLI keeps its own copy of the backend names so the docs build need not import vllm."""
    from vllm_omni.diffusion.data import ULYSSES_A2A_BACKENDS

    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    serve_parser = OmniServeCommand().subparser_init(subparsers)
    action = next(a for a in serve_parser._actions if "--ulysses-a2a-backend" in a.option_strings)

    assert tuple(action.choices) == ULYSSES_A2A_BACKENDS


def test_serve_parser_accepts_mh_moe_prefetch_overlap_layers() -> None:
    """The CLI exposes the overlap option of cross-card MoE experts and defaults to 0."""
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni", "--mh-moe-prefetch-overlap-layers", "1"])
    assert args.mh_moe_prefetch_overlap_layers == 1

    default = parser.parse_args(["serve", "fake-model", "--omni"])
    assert default.mh_moe_prefetch_overlap_layers == 0


def test_watermark_config_collision_uses_omni_validation(capsys: pytest.CaptureFixture[str]) -> None:
    """Ensure an upstream watermark argument is extended without a duplicate flag."""
    parser = TrackingArgumentParser()
    parser.add_argument("--watermark-config", type=json.loads)
    parser.maybe_override_argument(
        parser.add_argument_group("OmniConfig"),
        "--watermark-config",
        argument_type=_parse_watermark_config,
        default=None,
        help="test",
    )

    args = parser.parse_args(["--watermark-config", '{"modalities":{"audio":{"algorithm":"audioseal"}}}'])
    assert args.watermark_config == WatermarkConfig({"audio": {"algorithm": "audioseal"}})
    assert args.get_explicit_kwargs_dict()["watermark_config"] == args.watermark_config

    with pytest.raises(SystemExit):
        parser.parse_args(["--watermark-config", '{"algorithm":"gumbel","key":123}'])
    error = capsys.readouterr().err
    assert "configured per modality" in error


@pytest.mark.parametrize(
    "value",
    ['{"modalities": {"audio": null}}', '{"modalities": {"audio": "audioseal"}}', '{"modalities": []}'],
)
def test_watermark_config_requires_modality_config_object(value: str) -> None:
    """Ensure a modality value uses the nested config shape."""
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_watermark_config(value)


def test_serve_parser_accepts_strict_watermark_config() -> None:
    """Ensure strict mode is a global watermark setting."""
    config = _parse_watermark_config('{"strict": true, "modalities": {"audio": {"algorithm": "audioseal"}}}')

    assert config == WatermarkConfig({"audio": {"algorithm": "audioseal"}}, strict=True)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        # Modality settings placed at the top level point at the nested shape
        ('{"algorithm": "audioseal"}', "configured per modality"),
        ('{"audio": {"algorithm": "audioseal"}}', "configured per modality"),
        ('{"stirct": true, "modalities": {}}', "Unexpected keyword argument"),
        ('{"strict": "maybe", "modalities": {}}', "Input should be a valid boolean"),
    ],
)
def test_watermark_config_rejects_invalid_top_level(value: str, message: str) -> None:
    """Ensure invalid top-level watermark configs explain the expected shape."""
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        _parse_watermark_config(value)


def test_watermark_config_lists_registry_algorithms() -> None:
    """Ensure invalid algorithms report the modality's registered choices."""
    with pytest.raises(argparse.ArgumentTypeError, match="unsupported watermark algorithm"):
        _parse_watermark_config('{"modalities": {"audio": {"algorithm": "unknown"}}}')


def test_omni_rejects_untyped_watermark_config() -> None:
    """Ensure direct Omni use rejects transport mappings before startup."""
    with pytest.raises(TypeError, match="watermark_config must be a WatermarkConfig"):
        OmniBase("fake-model", watermark_config={"audio": {"algorithm": "audioseal"}})  # type: ignore[arg-type]


def test_serve_parser_accepts_no_async_chunk_and_marks_it_explicit() -> None:
    """``--no-async-chunk`` should parse to ``async_chunk=False`` and mark the
    shared deploy-level dest as explicitly provided by the user."""
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    cmd = OmniServeCommand()
    cmd.subparser_init(subparsers)

    argv = ["serve", "fake-model", "--omni", "--no-async-chunk"]
    args = parser.parse_args(argv)
    assert args.async_chunk is False

    explicit = args.get_explicit_kwargs_dict()
    assert args.get_explicit_kwargs_dict()
    assert not explicit["async_chunk"]
    assert (args.api_server_count or 1) == 1
    assert "api_server_count" not in explicit


@pytest.mark.parametrize("option", ["vae_fast_path", "vae_encode_fast_path"])
def test_serve_parser_accepts_vae_fast_path(option: str) -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni"])
    assert getattr(args, option) == "lossless"
    assert option not in args.get_explicit_kwargs_dict()

    flag = "--" + option.replace("_", "-")
    args = parser.parse_args(["serve", "fake-model", "--omni", flag, "channels_last"])
    assert getattr(args, option) == "channels_last"
    assert args.get_explicit_kwargs_dict()[option] == "channels_last"

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "fake-model", "--omni", flag, "fast"])


def _parse_serve_args(argv: list[str]) -> TrackingNamespace:
    """Parse a ``serve`` argv through the real Omni parser, returning the
    TrackingNamespace (with ``explicit_keys``) that ``validate`` receives."""
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)
    return parser.parse_args(argv)


def test_serve_parser_exposes_parallel_stage_init() -> None:
    argv = ["serve", "fake-model", "--omni"]
    assert _parse_serve_args(argv).parallel_stage_init is False
    assert _parse_serve_args([*argv, "--parallel-stage-init"]).parallel_stage_init is True


def test_serve_validate_accepts_parallel_stage_init_with_headless() -> None:
    """Headless launch logs a warning and keeps serial init instead of failing validation."""
    args = _parse_serve_args(
        [
            "serve",
            "fake-model",
            "--omni",
            "--headless",
            "--parallel-stage-init",
            "--stage-id",
            "1",
            "--omni-master-address",
            "127.0.0.1",
            "--omni-master-port",
            "20000",
        ]
    )
    OmniServeCommand().validate(args)
    assert args.parallel_stage_init is True


def test_video_output_warmup_cli_options() -> None:
    argv = ["serve", "fake-model", "--omni"]
    args = _parse_serve_args(argv)
    assert args.video_output_warmup is None
    args = _parse_serve_args([*argv, "--video-output-warmup", "warmup.json", "--video-output-warmup-timeout", "90"])
    assert args.video_output_warmup == "warmup.json"
    assert args.video_output_warmup_timeout == 90
    normalized = normalize_and_validate_diffusion_engine_ingress_kwargs(
        {"video_output_warmup": args.video_output_warmup, "video_output_warmup_timeout": 90}, stage_id=0
    )
    assert "video_output_warmup" not in normalized
    assert "video_output_warmup_timeout" not in normalized


@pytest.mark.parametrize("api_server_count", [1, 2])
def test_websocket_compression_is_an_opt_in_frontend_option(api_server_count: int) -> None:
    argv = ["serve", "fake-model", "--omni", "--api-server-count", str(api_server_count)]
    args = _parse_serve_args(argv)
    assert args.disable_websocket_compression is False
    assert "disable_websocket_compression" not in args.get_explicit_kwargs_dict()

    args = _parse_serve_args([*argv, "--disable-websocket-compression"])
    explicit = args.get_explicit_kwargs_dict()
    assert explicit["disable_websocket_compression"] is True
    normalized = normalize_and_validate_diffusion_engine_ingress_kwargs(
        {"disable_websocket_compression": explicit["disable_websocket_compression"]}, stage_id=0
    )
    assert "disable_websocket_compression" not in normalized


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["--log-stats"],
        ["--api-server-count", "2"],
    ],
)
def test_serve_rejects_log_stats_without_stage_metrics(flags: list[str]) -> None:
    args = _parse_serve_args(["serve", "fake-model", "--omni", "--no-collect-stage-metrics", *flags])

    with pytest.raises(ValueError, match="--no-collect-stage-metrics requires --disable-log-stats"):
        OmniServeCommand().validate(args)


@pytest.mark.parametrize(
    "flags",
    [
        ["--disable-log-stats"],
        ["--log-stats", "--disable-log-stats"],
        ["--headless"],
        ["--headless", "--log-stats"],
        ["--headless", "--log-stats", "--disable-log-stats"],
    ],
)
def test_serve_accepts_disabled_stage_metrics_when_logging_is_disabled_or_headless(
    flags: list[str], mocker: MockerFixture
) -> None:
    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")
    args = _parse_serve_args(["serve", "fake-model", "--omni", "--no-collect-stage-metrics", *flags])

    OmniServeCommand().validate(args)


@pytest.mark.parametrize("value, expected", [("0", 0), ("none", FRONTEND_ONLY_ID_FILTER)])
def test_parse_stage_id_valid_values(value: str, expected: int) -> None:
    """Ensure --stage-id takes a non-negative int or an explicit 'none'."""
    assert _parse_stage_id(value) == expected


@pytest.mark.parametrize("value", ["-1", "abc"])
def test_parse_stage_id_invalid_values(value: str) -> None:
    """Ensure --stage-id rejects negatives and non-integers."""
    with pytest.raises(argparse.ArgumentTypeError, match="non-negative integer or 'none'"):
        _parse_stage_id(value)


@pytest.mark.parametrize(
    "extra_argv, match",
    [
        (["--headless"], "--stage-id none cannot be used with --headless"),
        (["--omni-dp-size-local", "2"], "requires a numeric --stage-id"),
    ],
)
def test_serve_validate_rejects_stage_id_none_combinations(extra_argv: list[str], match: str) -> None:
    """Ensure --stage-id none is rejected where a local stage is required."""
    args = _parse_serve_args(
        [
            "serve",
            "fake-model",
            "--omni",
            "--stage-id",
            "none",
            "--omni-master-address",
            "127.0.0.1",
            "--omni-master-port",
            "20000",
            *extra_argv,
        ]
    )
    with pytest.raises(ValueError, match=match):
        OmniServeCommand().validate(args)


def test_serve_validate_accepts_stage_id_without_master(mocker: MockerFixture) -> None:
    """Ensure --stage-id N is valid without a master, so the server runs only stage N."""
    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")
    args = _parse_serve_args(["serve", "fake-model", "--omni", "--stage-id", "0"])

    OmniServeCommand().validate(args)


@pytest.mark.parametrize(
    "stage_argv",
    [["--stage-id", "none"], ["--stage-id", "0", "--omni-dp-size-local", "2"]],
)
def test_serve_validate_requires_master_for_remote_stages_or_local_replicas(stage_argv: list[str]) -> None:
    """Ensure a master is still required when every stage is remote, or when adding local replicas."""
    args = _parse_serve_args(["serve", "fake-model", "--omni", *stage_argv])
    with pytest.raises(ValueError, match="--omni-master-address and --omni-master-port to be set"):
        OmniServeCommand().validate(args)


def test_no_guardrails_is_only_forwarded_as_model_config(mocker: MockerFixture) -> None:
    """The CLI alias must not reach the strict diffusion config validator."""
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    OmniServeCommand().subparser_init(subparsers)
    args = parser.parse_args(["serve", "fake-model", "--omni", "--no-guardrails"])
    assert args.get_explicit_kwargs_dict()["no_guardrails"] is True

    # Keep the real CLI parser and config validator, but do not start a server.
    args.headless = True
    mocker.patch.dict("os.environ", {"VLLM_DISABLE_LOG_LOGO": "1"})
    mocker.patch("vllm_omni.entrypoints.cli.serve.run_headless")
    OmniServeCommand.cmd(args)

    explicit = args.get_explicit_kwargs_dict()
    normalized = normalize_and_validate_diffusion_engine_ingress_kwargs(explicit, stage_id=0)
    assert normalized["model_config"]["guardrails"] is False
    assert "no_guardrails" not in explicit


def test_omni_serve_requires_model_when_none_provided() -> None:
    """Regression for https://github.com/vllm-project/vllm-omni/issues/4158:
    ``vllm serve --omni`` with no model must fail fast instead of silently
    falling back to vLLM's default model and crashing in the diffusion worker.
    """
    args = _parse_serve_args(["serve", "--omni"])
    cmd = OmniServeCommand()
    with pytest.raises(ValueError, match="requires an explicit model"):
        cmd.validate(args)


@pytest.mark.parametrize(
    "argv",
    [
        # A deploy YAML supplied *without* an explicit model must still trip
        # the guard. It carries per-stage engine args only -- the
        # checkpoint is always threaded in from ``args.model`` -- so its mere
        # presence does not establish that a model was provided. Without an
        # explicit model ``args.model`` stays at vLLM's default and the launch
        # reproduces the issue-4158 diffusion-registry crash.
        ["serve", "--omni", "--deploy-config", "deploy.yaml"],
        # An empty/whitespace model must not satisfy the guard either -- this is
        # the ``--model "$MODEL"``-with-unset-var footgun. Otherwise the empty
        # value flows downstream and crashes with the same confusing error.
        ["serve", "", "--omni"],  # empty positional
        ["serve", "--omni", "--model", ""],  # empty --model
        ["serve", "--omni", "--model", "   "],  # whitespace-only --model
    ],
)
def test_omni_serve_rejects_missing_or_empty_model(argv: list[str]) -> None:
    """Regression for review feedback on PR #4167: a deploy YAML is not a
    model source, so ``--deploy-config`` alone must not bypass the
    require-a-model guard; neither may an empty/whitespace model value."""
    args = _parse_serve_args(argv)
    cmd = OmniServeCommand()
    with pytest.raises(ValueError, match="requires an explicit model"):
        cmd.validate(args)


@pytest.mark.parametrize(
    "argv",
    [
        ["serve", "fake-model", "--omni"],  # positional model
        ["serve", "--omni", "--model", "fake-model"],  # --model flag
        # An explicit model with a deploy YAML is the legitimate multi-stage
        # path and must pass the guard.
        ["serve", "fake-model", "--omni", "--deploy-config", "deploy.yaml"],
    ],
)
def test_omni_serve_accepts_explicit_model(argv: list[str], mocker: MockerFixture) -> None:
    """A model supplied positionally or via ``--model`` -- with or without a
    deploy YAML -- must NOT trip the require-a-model guard. Downstream
    validation is mocked so only the new guard is exercised."""
    mocker.patch(
        "vllm_omni.diffusion.utils.hf_utils.is_diffusion_model",
        return_value=False,
    )
    mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    args = _parse_serve_args(argv)
    cmd = OmniServeCommand()
    # Must not raise the "requires a model" error for any of these.
    cmd.validate(args)


@pytest.mark.parametrize(
    "model_class,exists,native",
    [
        ("AnimaPipeline", True, True),
        ("AnimaModularPipeline", True, True),
        ("AnimaPipeline", False, False),
        ("FluxPipeline", True, False),
        (None, True, False),
    ],
)
def test_serve_native_checkpoint_validation(model_class, exists, native, tmp_path, mocker):
    checkpoint = tmp_path / "anima.safetensors"
    if exists:
        checkpoint.touch()
    argv = ["serve", str(checkpoint), "--omni", "--revision", "pinned"]
    if model_class is not None:
        argv.extend(["--model-class-name", model_class])
    args = _parse_serve_args(argv)
    detect_model = mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    validate_llm = mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    OmniServeCommand().validate(args)

    if native:
        detect_model.assert_not_called()
        validate_llm.assert_not_called()
    else:
        detect_model.assert_called_once_with(str(checkpoint), revision="pinned")
        validate_llm.assert_called_once_with(args)


def test_serve_parser_accepts_strategy_config() -> None:
    """``--strategy-config`` must parse onto the ``strategy_config`` dest and be
    forwarded as an explicit kwarg so the engine can overlay the strategy."""
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    cmd = OmniServeCommand()
    cmd.subparser_init(subparsers)

    argv = ["serve", "fake-model", "--omni", "--strategy-config", "/tmp/strategy.yaml"]
    args = parser.parse_args(argv)
    assert args.strategy_config == "/tmp/strategy.yaml"
    assert args.get_explicit_kwargs_dict()["strategy_config"] == "/tmp/strategy.yaml"


def test_serve_parser_accepts_deploy_config() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni", "--deploy-config", "/tmp/deploy.yaml"])

    assert args.deploy_config == "/tmp/deploy.yaml"
    assert args.get_explicit_kwargs_dict()["deploy_config"] == "/tmp/deploy.yaml"


def test_serve_parser_accepts_video_output_transport() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(
        ["serve", "fake-model", "--omni", "--video-output-transport", '{"enable_device_postprocess": true}']
    )

    expected = {"enable_device_postprocess": True}
    assert args.video_output_transport == expected
    assert args.get_explicit_kwargs_dict()["video_output_transport"] == expected


@pytest.mark.parametrize("value", ["{not json", "[]"])
def test_serve_parser_rejects_invalid_video_output_transport(value: str) -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "fake-model", "--omni", "--video-output-transport", value])


def test_tracking_namespace_is_picklable_for_spawned_api_workers() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)
    args = parser.parse_args(["serve", "fake-model", "--omni", "--api-server-count", "2"])
    args._omni_stage_client_configs = [{"stage_addresses": {0: {0: {"input_address": "ipc://input"}}}}]

    restored = ForkingPickler.loads(ForkingPickler.dumps(args))

    assert restored.api_server_count == 2
    assert restored.get_explicit_kwargs_dict()["api_server_count"] == 2
    assert restored._omni_stage_client_configs == args._omni_stage_client_configs


@pytest.mark.parametrize("native_checkpoint", [False, True])
def test_serve_validate_rejects_multiple_api_servers_for_diffusion(
    mocker: MockerFixture, tmp_path, native_checkpoint: bool
) -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    cmd = OmniServeCommand()
    cmd.subparser_init(subparsers)
    argv = ["serve", "fake-diffusion-model", "--omni", "--api-server-count", "2"]
    if native_checkpoint:
        checkpoint = tmp_path / "anima.safetensors"
        checkpoint.touch()
        argv[1] = str(checkpoint)
        argv.extend(["--model-class-name", "AnimaPipeline"])
    args = parser.parse_args(argv)

    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=not native_checkpoint)
    validate = mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    with pytest.raises(ValueError, match="not supported for diffusion"):
        cmd.validate(args)

    validate.assert_not_called()


def test_serve_validate_rejects_sleep_mode_with_multiple_api_servers(mocker: MockerFixture) -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    cmd = OmniServeCommand()
    cmd.subparser_init(subparsers)
    args = parser.parse_args(["serve", "fake-model", "--omni", "--api-server-count", "2", "--enable-sleep-mode"])

    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    with pytest.raises(ValueError, match="enable-sleep-mode"):
        cmd.validate(args)


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("downstream_async_chunk", [False, True])
def test_build_multi_api_stage_runtime_matches_current_constructor(
    mocker: MockerFixture, typed: bool, downstream_async_chunk: bool
) -> None:
    from vllm_omni.entrypoints.cli import serve as serve_module

    args = TrackingNamespace(
        argparse.Namespace(
            model="dummy-model",
            model_tag=None,
            stage_init_timeout=1,
            tokenizer=None,
            disable_log_stats=False,
        ),
        frozenset({"model"}),
    )
    if typed:
        from vllm_omni.config.omni_config import VllmOmniARStageConfig
        from vllm_omni.config.stage_config import StagePipelineConfig

        stages = [
            VllmOmniARStageConfig(stage_pipeline_config=StagePipelineConfig(stage_id=i, model_stage="ar"))
            for i in range(2)
        ]
        stages[1].connector_config.async_chunk = downstream_async_chunk
    else:
        stages = [
            _FakeStageConfig(
                stage_id=i,
                engine_args=_FakeStageEngineArgs(
                    async_chunk=bool(i and downstream_async_chunk), enable_sleep_mode=False
                ),
            )
            for i in range(2)
        ]
    mocker.patch("vllm_omni.entrypoints.omni_base.omni_snapshot_download", return_value="dummy-model")
    mocker.patch(
        "vllm_omni.config.config_factory.with_trust_remote_code_override",
        side_effect=lambda kwargs, _trust: kwargs,
    )
    mocker.patch("vllm_omni.entrypoints.utils.parse_stage_overrides", return_value={})
    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        return_value=OmniConfigResolution(config_path="dummy-config", stage_configs=tuple(stages)),
    )

    runtime = serve_module._build_multi_api_stage_runtime(args, 2)

    assert runtime._client_count == 1
    assert runtime._client_index == 0
    assert runtime._async_chunk is downstream_async_chunk


@pytest.mark.parametrize("typed", [False, True])
def test_build_multi_api_stage_runtime_rejects_sleep_enabled_in_stage_config(
    mocker: MockerFixture, typed: bool
) -> None:
    from vllm_omni.entrypoints.cli import serve as serve_module

    args = TrackingNamespace(
        argparse.Namespace(
            model="dummy-model",
            model_tag=None,
            stage_init_timeout=1,
            tokenizer=None,
            disable_log_stats=False,
        ),
        frozenset({"model"}),
    )
    stage_config = _FakeStageConfig(
        stage_id=3,
        engine_args=_FakeStageEngineArgs(async_chunk=False, enable_sleep_mode=True),
    )
    if typed:
        from vllm_omni.config.omni_config import VllmOmniARStageConfig
        from vllm_omni.config.stage_config import StagePipelineConfig

        typed_stage = VllmOmniARStageConfig(stage_pipeline_config=StagePipelineConfig(stage_id=3, model_stage="ar"))
        typed_stage.model_config.enable_sleep_mode = True
        stage_config = typed_stage
    mocker.patch("vllm_omni.entrypoints.omni_base.omni_snapshot_download", return_value="dummy-model")
    mocker.patch(
        "vllm_omni.config.config_factory.with_trust_remote_code_override",
        side_effect=lambda kwargs, _trust: kwargs,
    )
    mocker.patch("vllm_omni.entrypoints.utils.parse_stage_overrides", return_value={})
    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        return_value=OmniConfigResolution(config_path="dummy-config", stage_configs=(stage_config,)),
    )

    with pytest.raises(ValueError, match=r"sleep mode.*stage\(s\) \[3\]"):
        serve_module._build_multi_api_stage_runtime(args, 2)


def test_run_multi_api_server_omni_starts_workers_after_shared_engine_launch(
    mocker: MockerFixture,
) -> None:
    from vllm_omni.entrypoints.cli import serve as serve_module

    mocker.patch.object(platforms, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    args = TrackingNamespace(
        argparse.Namespace(api_server_count=2, shutdown_timeout=1, deploy_config="minicpmo_4_5_2device.yaml"),
        frozenset({"api_server_count", "shutdown_timeout", "deploy_config"}),
    )
    socket = mocker.Mock()
    primary_addresses = EngineZmqAddresses(
        inputs=["ipc://input-0", "ipc://input-1"],
        outputs=["ipc://output-0", "ipc://output-1"],
    )
    engine_launch = StageEngineLaunch(
        client_configs=[{"client_count": 2, "client_index": index, "stage_addresses": {}} for index in range(2)],
        resources=[StageReplicaResources(addresses=primary_addresses)],
    )
    runtime = mocker.MagicMock()
    runtime.launch_stage_engines.return_value.__enter__.return_value = engine_launch
    runtime.launch_stage_engines.return_value.__exit__.return_value = False

    manager = mocker.Mock()
    manager.processes = [mocker.Mock()]

    mocker.patch.object(serve_module, "_build_multi_api_stage_runtime", return_value=runtime)
    mocker.patch.object(serve_module, "_wait_for_multi_api_server_completion")
    mocker.patch("signal.signal")
    mocker.patch("vllm.entrypoints.launchers.launcher.setup_server", return_value=("127.0.0.1:8000", socket))
    mocker.patch("vllm.v1.metrics.prometheus.setup_multiprocess_prometheus")

    start_manager = mocker.patch.object(serve_module, "_start_api_server_process_manager", return_value=manager)

    serve_module.run_multi_api_server_omni(args)

    assert args._omni_stage_client_configs is engine_launch.client_configs
    start_manager.assert_called_once()
    manager_kwargs = start_manager.call_args.kwargs
    assert manager_kwargs["num_servers"] == 2
    assert [listener.address for listener in manager_kwargs["input_listeners"]] == ["ipc://input-0", "ipc://input-1"]
    assert [listener.address for listener in manager_kwargs["output_listeners"]] == ["ipc://output-0", "ipc://output-1"]
    assert manager_kwargs["target_server_fn"] is serve_module.run_omni_api_server_worker_proc
    assert engine_launch.watched_frontend_processes == manager.processes
    runtime.shutdown.assert_called_once_with()
    socket.close.assert_called_once_with()


def test_start_api_server_process_manager_cleans_up_partial_start(mocker: MockerFixture) -> None:
    from vllm_omni.entrypoints.cli import serve as serve_module

    first_process = mocker.Mock(name="first_process")
    second_process = mocker.Mock(name="second_process")
    second_process.start.side_effect = RuntimeError("spawn failed")
    spawn_context = mocker.Mock()
    spawn_context.Process.side_effect = [first_process, second_process]
    mocker.patch("vllm.v1.utils.multiprocessing.get_context", return_value=spawn_context)
    shutdown = mocker.patch("vllm.v1.utils.shutdown")

    def _listener(address: str):
        return mocker.Mock(address=address, socket=None)

    input_listeners = [_listener("ipc://input-0"), _listener("ipc://input-1")]
    output_listeners = [_listener("ipc://output-0"), _listener("ipc://output-1")]

    with pytest.raises(RuntimeError, match="spawn failed"):
        serve_module._start_api_server_process_manager(
            listen_address="127.0.0.1:8000",
            sock=mocker.Mock(),
            args=argparse.Namespace(),
            num_servers=2,
            input_listeners=input_listeners,
            output_listeners=output_listeners,
            target_server_fn=mocker.Mock(),
        )

    first_process.start.assert_called_once_with()
    second_process.start.assert_called_once_with()
    # Since upstream f226af0e11 the manager owns the rollback: it shuts down
    # the processes it recorded and cleans every listener up.
    shutdown.assert_called_once_with([first_process, second_process], timeout=None)
    for listener in [*input_listeners, *output_listeners]:
        listener.cleanup.assert_called_once_with()


def test_wait_for_multi_api_server_completion_rejects_engine_failure(
    mocker: MockerFixture,
) -> None:
    from vllm_omni.entrypoints.cli import serve as serve_module

    api_process = _FakeProcess(sentinel="api-0", exitcode=None, name="api-0", pid=10)
    engine_process = _FakeProcess(sentinel="engine-0", exitcode=4, name="engine-0", pid=20)
    manager = _FakeProcessOwner(processes=[api_process])
    engine_launch = StageEngineLaunch(
        client_configs=[],
        resources=[StageReplicaResources(manager=_FakeProcessOwner(processes=[engine_process]))],
    )
    mocker.patch("multiprocessing.connection.wait", return_value=["engine-0"])

    with pytest.raises(RuntimeError, match=r"Shared stage engine process engine-0 .* exited with code 4"):
        serve_module._wait_for_multi_api_server_completion(manager, engine_launch)


def test_serve_parser_rejects_stage_configs_path() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "fake-model", "--omni", "--stage-configs-path", "/tmp/stages.yaml"])


def test_serve_parser_accepts_four_way_cfg_parallelism() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni", "--cfg-parallel-size", "4"])

    assert args.cfg_parallel_size == 4


def test_serve_parser_accepts_robot_openpi_idle_timeout() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni", "--robot-openpi-idle-timeout", "0"])

    assert args.robot_openpi_idle_timeout == 0
    assert args.get_explicit_kwargs_dict()["robot_openpi_idle_timeout"] == 0


def test_serve_parser_rejects_negative_robot_openpi_idle_timeout() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "fake-model", "--omni", "--robot-openpi-idle-timeout", "-1"])


@pytest.mark.parametrize("flag", ["--ulysses-a2a-permute", "--no-ulysses-a2a-permute"])
def test_serve_parser_rejects_removed_ulysses_a2a_permute(flag: str) -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "fake-model", "--omni", flag])


def test_serve_parser_accepts_ulysses_overlap_chunks() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(
        ["serve", "fake-model", "--omni", "--ulysses-a2a-backend", "copy_engine", "--ulysses-overlap-chunks", "4"]
    )

    assert args.ulysses_overlap_chunks == 4
    assert args.get_explicit_kwargs_dict()["ulysses_overlap_chunks"] == 4


def test_serve_parser_accepts_server_level_mixfusion_flags() -> None:
    """The server-level MixFusion knobs are modeled on ``OrchestratorArgs`` and
    ``StageDeployConfig`` but must also be registered in the serve parser, so
    ``vllm serve ... --omni --enable-mixfusion`` parses and the explicit values
    reach a diffusion stage's runtime overrides."""
    from vllm_omni.config.omni_config import StageExecutionType, _stage_cli_overrides

    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(
        [
            "serve",
            "fake-model",
            "--omni",
            "--enable-mixfusion",
            "--mixfusion-min-chunk-tokens",
            "512",
            "--mixfusion-max-chunks",
            "64",
        ]
    )

    assert args.enable_mixfusion is True
    assert args.mixfusion_min_chunk_tokens == 512
    assert args.mixfusion_max_chunks == 64

    # The explicit flags survive the orchestrator blacklist (they are
    # deploy-schema keys) and the diffusion stage's CLI field gate.
    explicit = args.get_explicit_kwargs_dict()
    stage_overrides = _stage_cli_overrides(0, explicit, execution_type=StageExecutionType.DIFFUSION)
    assert stage_overrides["enable_mixfusion"] is True
    assert stage_overrides["mixfusion_min_chunk_tokens"] == 512
    assert stage_overrides["mixfusion_max_chunks"] == 64


def test_serve_parser_mixfusion_flags_absent_leave_deploy_yaml_in_force() -> None:
    """Unset MixFusion flags must stay out of the explicit kwargs dict so the
    deploy YAML's per-stage ``enable_mixfusion`` values apply unchanged."""
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni"])

    assert args.enable_mixfusion is None
    assert args.mixfusion_min_chunk_tokens is None
    assert args.mixfusion_max_chunks is None
    explicit = args.get_explicit_kwargs_dict()
    assert "enable_mixfusion" not in explicit
    assert "mixfusion_min_chunk_tokens" not in explicit
    assert "mixfusion_max_chunks" not in explicit


def test_serve_parser_accepts_no_enable_mixfusion() -> None:
    """``--no-enable-mixfusion`` carries an explicit False so a deploy YAML
    stage enabled with ``enable_mixfusion: true`` can be disabled from the CLI."""
    from vllm_omni.config.omni_config import StageExecutionType, _stage_cli_overrides

    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni", "--no-enable-mixfusion"])

    assert args.enable_mixfusion is False
    explicit = args.get_explicit_kwargs_dict()
    assert explicit["enable_mixfusion"] is False

    stage_overrides = _stage_cli_overrides(0, explicit, execution_type=StageExecutionType.DIFFUSION)
    assert stage_overrides["enable_mixfusion"] is False


def test_serve_parser_accepts_diffusion_quantization_config() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)
    expected = {"transformer": {"method": "torchao_float8_weight_only"}}

    args = parser.parse_args(
        [
            "serve",
            "Boogu/Boogu-Image-0.1-Base-fp8",
            "--omni",
            "--diffusion-quantization-config",
            '{"transformer":{"method":"torchao_float8_weight_only"}}',
        ]
    )

    assert args.diffusion_quantization_config == expected
    assert args.get_explicit_kwargs_dict()["diffusion_quantization_config"] == expected


def _make_headless_args(*, explicit_keys: frozenset[str] | None = None, **kwargs) -> TrackingNamespace:
    defaults = {
        "model": "fake-model",
        "stage_id": 0,
        "replica_id": 0,
        "omni_master_address": "127.0.0.1",
        "omni_master_port": 26000,
        "omni_replica_address": None,
        "omni_dp_size_local": 1,
        "worker_backend": "multi_process",
        "deploy_config": None,
        "log_stats": False,
        "disable_log_stats": False,
        "stage_init_timeout": 600,
        "tokenizer": None,
        "watermark_config": None,
    }
    ns_kwargs = {**defaults, **kwargs}
    ns = argparse.Namespace(**ns_kwargs)
    return TrackingNamespace(
        unfiltered_ns=ns,
        explicit_keys=frozenset(ns.__dict__.keys()) if explicit_keys is None else explicit_keys,
    )


def test_run_headless_requires_stage_id() -> None:
    args = _make_headless_args(stage_id=None)
    with pytest.raises(ValueError, match="--stage-id is required"):
        run_headless(args)


def test_run_headless_requires_master_address() -> None:
    args = _make_headless_args(omni_master_address=None)
    with pytest.raises(ValueError, match="--omni-master-address and --omni-master-port"):
        run_headless(args)


def test_run_headless_requires_master_port() -> None:
    args = _make_headless_args(omni_master_port=None)
    with pytest.raises(ValueError, match="--omni-master-address and --omni-master-port"):
        run_headless(args)


def test_run_headless_rejects_non_multiprocess_worker_backend() -> None:
    args = _make_headless_args(worker_backend="ray")
    with pytest.raises(ValueError, match="worker_backend=multi_process"):
        run_headless(args)


def test_run_headless_warns_and_drops_parallel_stage_init(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    captured_kwargs: dict[str, object] = {}

    def _capture_and_stop(model, kwargs, **_extra):
        captured_kwargs.update(kwargs)
        raise RuntimeError("captured")

    mocker.patch("vllm_omni.entrypoints.cli.serve.prepare_stage_config_inputs", side_effect=_capture_and_stop)
    args = _make_headless_args(parallel_stage_init=True)
    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="captured"):
        run_headless(args)

    assert "parallel_stage_init has no effect in single-stage mode" in caplog.text
    assert "parallel_stage_init" not in captured_kwargs


# ---------------------------------------------------------------------------
# --stage-overrides parsing at the serving boundary
# ---------------------------------------------------------------------------


def test_parse_stage_overrides_valid_json() -> None:
    """A valid JSON string is parsed into the nested per-stage dict."""
    parsed = _parse_stage_overrides('{"0": {"devices": "0,1"}, "1": {"devices": "2"}}')
    assert parsed == {"0": {"devices": "0,1"}, "1": {"devices": "2"}}


@pytest.mark.parametrize("stage_id", ["0", "00"])
def test_serve_parser_parses_stage_overrides_before_resolution(stage_id: str) -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(
        [
            "serve",
            "fake-model",
            "--omni",
            "--stage-overrides",
            f'{{"{stage_id}": {{"devices": "0,1"}}}}',
        ]
    )

    assert args.stage_overrides == {"0": {"devices": "0,1"}}


def test_serve_parser_accepts_empty_stage_overrides_as_noop() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)

    args = parser.parse_args(["serve", "fake-model", "--omni", "--stage-overrides", "{}"])

    assert args.stage_overrides == {}


def test_parse_stage_overrides_invalid_json_raises() -> None:
    """Invalid JSON fails at the serving boundary with the raw input."""
    bad = "{not valid json}"
    with pytest.raises(argparse.ArgumentTypeError) as excinfo:
        _parse_stage_overrides(bad)
    message = str(excinfo.value)
    assert message.startswith("--stage-overrides is not valid JSON:")
    assert f"Got: {bad!r}" in message


@pytest.mark.parametrize(
    "payload",
    ['{"abc": {}}', '{"-1": {}}', '{"1.5": {}}', '{"\uff10": {}}'],
)
def test_parse_stage_overrides_rejects_invalid_stage_ids(payload: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="non-negative integer stage ids"):
        _parse_stage_overrides(payload)


def test_parse_stage_overrides_rejects_duplicate_logical_stage_ids() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="more than one key for stage 0"):
        _parse_stage_overrides('{"0": {"enforce_eager": true}, "00": {"enforce_eager": false}}')


def test_parse_stage_overrides_preserves_arbitrary_override_fields() -> None:
    parsed = _parse_stage_overrides(
        '{"0": {"extras": {"ltx2_use_conv_vae": true}, "kv_cache_dtype": "fp8", "typo_field_xyz": 1}}'
    )
    assert parsed["0"] == {
        "extras": {"ltx2_use_conv_vae": True},
        "kv_cache_dtype": "fp8",
        "typo_field_xyz": 1,
    }


def test_serve_warns_once_per_ignored_stage_override(caplog: pytest.LogCaptureFixture, mocker: MockerFixture) -> None:
    mocker.patch.dict("os.environ", {"VLLM_DISABLE_LOG_LOGO": "1"})
    launch = mocker.patch("vllm_omni.entrypoints.cli.serve.run_multi_api_server_omni")
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser")
    OmniServeCommand().subparser_init(subparsers)

    with caplog.at_level(logging.WARNING):
        args = parser.parse_args(
            [
                "serve",
                "fake-model",
                "--omni",
                "--api-server-count",
                "2",
                "--stage-overrides",
                '{"0": {"session_mode": "duplex", "duplex_session.idle_ttl_s": 60, "env": {"TEST_ENV": "1"}}}',
            ]
        )
        OmniServeCommand.cmd(args)

    assert [message for message in caplog.messages if "Ignoring --stage-overrides" in message] == [
        "Ignoring --stage-overrides['0']['session_mode']: set 'session_mode' in the deploy config instead.",
        "Ignoring --stage-overrides['0']['duplex_session.idle_ttl_s']: set 'duplex_session' in the deploy config instead.",
    ]
    launch.assert_called_once_with(args)
    assert args.get_explicit_kwargs_dict()["stage_overrides"] == {"0": {"env": {"TEST_ENV": "1"}}}


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        ([], None),
        (["--stage-id", "none"], None),
        (["--stage-id", "0"], [0.25, 0.8, 0.15]),
        (
            ["--stage-id", "0", "--stage-overrides", '{"0": {"gpu_memory_utilization": 0.4}}'],
            [0.4, 0.8, 0.15],
        ),
        (
            ["--stage-overrides", '{"01": {"gpu_memory_utilization": 0.4}, "2": {"gpu_memory_utilization": 0.3}}'],
            [0.25, 0.4, 0.3],
        ),
    ],
)
def test_serve_stage_owned_flag_targets_at_most_one_stage(
    extra_args: list[str], expected: list[float] | None, mocker: MockerFixture
) -> None:
    pipeline = resolve_pipeline_config("qwen2_5_omni")
    assert pipeline is not None
    mocker.patch("vllm_omni.config.config_factory.StageConfigFactory.get_pipeline_config", return_value=pipeline)
    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    mocker.patch.dict("os.environ", {"VLLM_DISABLE_LOG_LOGO": "1"})
    mocker.patch.object(platforms.current_omni_platform, "device_name", "cuda")
    parser = TrackingArgumentParser()
    command = OmniServeCommand()
    command.subparser_init(parser.add_subparsers(dest="subparser"))
    distributed_args = ["--omni-master-address", "127.0.0.1", "--omni-master-port", "26000"]
    args = parser.parse_args(
        ["serve", "fake-model", "--omni", "--gpu-memory-utilization", "0.25", *distributed_args, *extra_args]
    )
    command.validate(args)
    budgets: list[float] = []

    async def resolve_before_startup(args: TrackingNamespace) -> None:
        inputs = prepare_stage_config_inputs(args.model, args.get_explicit_kwargs_dict(), trust_remote_code=None)
        config = resolve_omni_config(
            inputs.model,
            trust_remote_code=inputs.trust_remote_code,
            cli_overrides=inputs.kwargs,
            deploy_config_path=inputs.deploy_config_path,
            stage_overrides=inputs.stage_overrides,
            strategy_config_path=inputs.strategy_config_path,
        )
        budgets.extend(stage.cache_config.gpu_memory_utilization for stage in config.stage_configs)

    mocker.patch("vllm_omni.entrypoints.cli.serve.omni_run_server", resolve_before_startup)
    if expected is None:
        with pytest.raises(ValueError, match=r"--gpu-memory-utilization .*\[0, 1, 2\].*--stage-overrides"):
            OmniServeCommand.cmd(args)
    else:
        OmniServeCommand.cmd(args)
        assert budgets == expected


def test_parse_stage_overrides_warns_and_skips_non_stage_fields(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="vllm_omni.entrypoints.utils"):
        parsed = parse_stage_overrides(
            '{"0": {"session_mode": "duplex", "duplex_session.idle_ttl_s": 60, "env": {"TEST_ENV": "1"}}}'
        )

    assert parsed == {"0": {"env": {"TEST_ENV": "1"}}}
    assert "session_mode" in caplog.text
    assert "duplex_session.idle_ttl_s" in caplog.text


def test_parse_stage_overrides_rejects_non_dict_top_level() -> None:
    """Top-level must be a JSON object (dict). A list, scalar, or non-dict
    mapping is rejected with a ValueError naming ``--stage-overrides`` and
    pointing at the bad shape. Without this guard, ``json.loads`` happily
    returns a list/scalar and the override silently never applies."""
    for bad in ("[1, 2, 3]", '"oops"', "42"):
        with pytest.raises(ValueError, match="must be a JSON object"):
            parse_stage_overrides(bad)


def test_parse_stage_overrides_rejects_non_integer_stage_id() -> None:
    """Stage-id keys must be non-negative ASCII integer strings. Letters,
    signs, floats, Unicode digit classes, and integer (non-string) keys all
    fail. ``str.isdigit() and str.isascii()`` is the minimal check: it
    rejects ``"-1"``, ``"abc"``, ``"1.5"``, fullwidth ``"０"``, and bare ``1``.

    Note: ``json.loads`` normalizes integer object keys (``{"1": {}}``) into
    the string ``"1"`` and would pass our digit check, so the integer-key case
    is exercised via the already-parsed-dict code path (``parse_stage_overrides({1: {}})``)."""
    bad_string_keys = ('"abc"', '"-1"', '"1.5"', '"\uff10"')
    for bad_key in bad_string_keys:
        with pytest.raises(ValueError, match="non-negative integer stage ids"):
            parse_stage_overrides("{" + bad_key + ": {}}")
    # Integer (non-string) key: must reach the structural check, not the JSON
    # parser, so pass an already-parsed mapping directly.
    with pytest.raises(ValueError, match="non-negative integer stage ids"):
        parse_stage_overrides({1: {}})


def test_parse_stage_overrides_accepts_stage_merge_extras_and_engine_args() -> None:
    """The parser retains stage fields and unknown keys for downstream validation.

    - ``extras`` is read by the default-diffusion fallback
      (``async_omni_engine.py``); registered pipelines carry it on
      ``StagePipelineConfig.extras`` directly.
    - Engine arguments (``kv_cache_dtype``, ``stage_connector_spec``, ...)
      are forwarded as ``stage_<id>_<key>`` and applied via
      ``OmniEngineArgs``.
    - Unknown keys such as ``typo_field_xyz`` are dropped with a warning
      when filtered against ``OmniEngineArgs``.
    """
    parsed = parse_stage_overrides(
        '{"0": {"extras": {"ltx2_use_conv_vae": true},'
        ' "kv_cache_dtype": "fp8", "seed": 42,'
        ' "stage_connector_spec": {"name": "SharedMemoryConnector", "extra": {}},'
        ' "typo_field_xyz": 1}}'
    )
    assert parsed == {
        "0": {
            "extras": {"ltx2_use_conv_vae": True},
            "kv_cache_dtype": "fp8",
            "seed": 42,
            "stage_connector_spec": {"name": "SharedMemoryConnector", "extra": {}},
            "typo_field_xyz": 1,
        },
    }
    # Already-parsed mapping path carries the same trust.
    assert parse_stage_overrides(dict(parsed)) == parsed


def test_parse_stage_overrides_accepts_empty_inner_dict() -> None:
    """Per-stage overrides may be empty (``{}``): shape stays valid, every
    stage simply receives no per-stage tweaks. Locks in the
    ``not parsed`` -> ``None`` short-circuit's twin: an outer
    non-empty dict with empty inner dicts is a valid no-op pass-through."""
    parsed = parse_stage_overrides('{"0": {}, "1": {}}')
    assert parsed == {"0": {}, "1": {}}


def test_run_headless_forwards_parsed_stage_overrides(mocker: MockerFixture) -> None:
    """The headless resolver receives the mapping parsed by argparse."""
    captured: dict = {}

    def _fake_resolve(*args, **kwargs):
        captured["args"] = args
        captured.update(kwargs)
        # Return a stage that does NOT match stage_id=0 so run_headless stops
        # right after the resolver call (we only care about how it was called).
        return _resolved(SimpleNamespace(stage_id=99))

    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        side_effect=_fake_resolve,
    )

    args = _make_headless_args(
        stage_id=0,
        deploy_config="/tmp/deploy.yaml",
        strategy_config="/tmp/strategy.yaml",
        stage_overrides={"0": {"devices": "0,1"}, "1": {"devices": "2"}},
    )
    with pytest.raises(ValueError, match="No stage config found for stage_id=0"):
        run_headless(args)

    assert captured["args"] == ("fake-model",)
    assert captured["deploy_config_path"] == "/tmp/deploy.yaml"
    assert captured["stage_overrides"] == {"0": {"devices": "0,1"}, "1": {"devices": "2"}}
    assert captured["strategy_config_path"] == "/tmp/strategy.yaml"


def test_parse_stage_overrides_rejects_non_mapping_values() -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="JSON object"):
        _parse_stage_overrides('["not", "a", "mapping"]')
    with pytest.raises(argparse.ArgumentTypeError, match="must be an object"):
        _parse_stage_overrides('{"0": "not a mapping"}')


def test_run_headless_raises_when_stage_id_not_in_configs(mocker: MockerFixture) -> None:
    """Headless looks up its assigned stage_id in the loaded deploy YAML and
    fails fast when the launcher's --stage-id doesn't match any entry."""
    other_stage = SimpleNamespace(stage_id=99)
    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        return_value=_resolved(other_stage),
    )

    args = _make_headless_args(stage_id=0)
    with pytest.raises(ValueError, match="No stage config found for stage_id=0"):
        run_headless(args)


# ---------------------------------------------------------------------------
# run_headless happy paths
# ---------------------------------------------------------------------------


def _make_stage_cfg(stage_id: int, stage_type: str) -> SimpleNamespace:
    """Build a stage config that satisfies every attribute run_headless reads.

    Notably ``engine_args`` is a real dict (not a Mock) so
    ``get_stage_devices_per_replica`` can call ``.get("tensor_parallel_size")``
    and feed the result through ``int()`` without TypeError.
    """
    return SimpleNamespace(
        stage_id=stage_id,
        stage_type=stage_type,
        # No "devices" key -> split_devices_for_replicas skipped, each replica
        # inherits the launcher's CUDA_VISIBLE_DEVICES.
        runtime=None,
        engine_args={},
    )


_HEADLESS_DEPLOYMENT_ID = "test-deployment-id"


def _patch_headless_deployment_id(mocker: MockerFixture, *, module: Any | None = None) -> None:
    """Headless tests mock registration; also stub the deployment-id prefetch."""
    target = module if module is not None else "vllm_omni.engine.stage_engine_startup.fetch_deployment_id"
    if module is None:
        mocker.patch(target, return_value=_HEADLESS_DEPLOYMENT_ID)
    else:
        mocker.patch.object(module, "fetch_deployment_id", return_value=_HEADLESS_DEPLOYMENT_ID)


@pytest.fixture
def headless_llm(mocker: MockerFixture) -> SimpleNamespace:
    from vllm_omni.engine.stage_engine_startup import StageRegistrationResponse

    stage_cfg = _make_stage_cfg(0, stage_type="llm")
    stage_cfg.engine_args["async_chunk"] = True
    parallel_config = SimpleNamespace(
        data_parallel_size_local=1,
        data_parallel_rank=0,
        data_parallel_rank_local=0,
        node_rank_within_dp=0,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(), parallel_config=parallel_config, needs_dp_coordinator=False
    )
    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        return_value=_resolved(stage_cfg),
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.prepare_engine_environment")
    mocker.patch("vllm_omni.engine.stage_init_utils.load_omni_transfer_config_for_model", return_value=None)
    _patch_headless_deployment_id(mocker)
    mocker.patch(
        "vllm_omni.distributed.omni_connectors.utils.initialization.resolve_omni_kv_config_for_stage",
        return_value=(None, None, None),
    )
    mock_connector_spec = mocker.patch(
        "vllm_omni.engine.stage_init_utils.get_stage_connector_spec",
        return_value={},
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.build_engine_args_dict", return_value={})
    mocker.patch(
        "vllm_omni.engine.stage_init_utils.build_vllm_config",
        return_value=(vllm_config, object),
    )
    mock_register = mocker.patch(
        "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
        return_value=StageRegistrationResponse(
            handshake_address="tcp://127.0.0.1:26001",
            input_address="tcp://127.0.0.1:26002",
            output_address="tcp://127.0.0.1:26003",
            replica_id=0,
            coordinator_router_address="tcp://127.0.0.1:26100",
            deployment_id=_HEADLESS_DEPLOYMENT_ID,
        ),
    )
    mocker.patch("signal.signal")
    return SimpleNamespace(
        stage=stage_cfg,
        model_config=vllm_config.model_config,
        parallel=parallel_config,
        connector_spec=mock_connector_spec,
        register=mock_register,
    )


@pytest.mark.parametrize("node_rank", [0, 1])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "launch-error"])
def test_run_headless_scopes_stage_env_to_spawn(
    headless_llm: SimpleNamespace, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, node_rank: int, fail: bool
) -> None:
    from vllm_omni.config.omni_config import OmniStageRuntimeConfig

    key = "VLLM_OMNI_TEST_HEADLESS_ENV"
    monkeypatch.setenv(key, "parent")
    headless_llm.stage.runtime_config = OmniStageRuntimeConfig(env={key: "stage"})
    headless_llm.parallel.node_rank_within_dp = node_rank
    headless_llm.parallel.master_addr = "127.0.0.1"
    headless_llm.parallel.master_port = 26000
    worker = mocker.Mock()

    def spawn(*args, **kwargs):
        assert os.environ[key] == "stage"
        if fail:
            raise RuntimeError("spawn failed")
        return worker

    def monitor(*args, **kwargs):
        assert os.environ[key] == "parent"

    target = (
        "vllm.v1.executor.multiproc_executor.MultiprocExecutor"
        if node_rank
        else "vllm_omni.engine.stage_engine_core_proc_manager.StageEngineCoreProcManager"
    )
    constructor = mocker.patch(target, side_effect=spawn)
    wait = worker.start_worker_monitor if node_rank else worker.monitor_engine_liveness
    wait.side_effect = monitor
    if fail:
        with pytest.raises(RuntimeError, match="spawn failed"):
            run_headless(_make_headless_args())
        wait.assert_not_called()
    else:
        run_headless(_make_headless_args())
        wait.assert_called_once()
    constructor.assert_called_once()
    assert os.environ[key] == "parent"


@pytest.mark.parametrize(
    ("builder", "disable_log_stats", "expected"),
    [(None, False, False), ("pipeline.send_chunk", False, True), ("pipeline.send_chunk", True, False)],
)
def test_headless_middle_stage_preserves_step_metrics(
    headless_llm: SimpleNamespace, mocker: MockerFixture, builder: str | None, disable_log_stats: bool, expected: bool
) -> None:
    config = headless_llm.model_config
    config.async_chunk = True
    config.final_output = False
    config.stage_connector_config = {"extra": {"role": "receiver"}}
    config.custom_process_next_stage_input_func = builder
    launch = mocker.patch("vllm_omni.engine.stage_engine_startup.launch_headless_llm_replicas")
    run_headless(_make_headless_args(disable_log_stats=disable_log_stats))
    assert launch.call_args.kwargs["log_stats"] is expected


def test_run_headless_llm_registers_with_auto_assigned_replica_id(
    mocker: MockerFixture, headless_llm: SimpleNamespace
) -> None:
    stage_cfg = headless_llm.stage
    mock_register = headless_llm.register
    mock_connector_spec = headless_llm.connector_spec
    engine_manager = mocker.Mock()
    mock_manager_cls = mocker.patch(
        "vllm_omni.engine.stage_engine_core_proc_manager.StageEngineCoreProcManager",
        return_value=engine_manager,
    )

    run_headless(_make_headless_args(stage_id=0))

    # The launcher must request auto-assignment (replica_id=None) and the
    # full response so it can wire the master-allocated coordinator into the
    # spawned subprocess. LLM uses head-owned sockets: the head binds all
    # three sockets (handshake, input, output) and the worker connects.
    assert mock_register.call_count == 1
    kwargs = mock_register.call_args.kwargs
    assert kwargs["omni_master_address"] == "127.0.0.1"
    assert kwargs["omni_master_port"] == 26000
    assert kwargs["omni_stage_id"] == 0
    assert kwargs["omni_stage_config"] is stage_cfg
    assert kwargs["replica_id"] is None
    assert "socket_ownership" not in kwargs
    assert mock_connector_spec.call_args.kwargs["async_chunk"] is True

    assert mock_manager_cls.call_count == 1
    mgr_kwargs = mock_manager_cls.call_args.kwargs
    assert mgr_kwargs["local_engine_count"] == 1
    assert mgr_kwargs["local_client"] is False
    assert mgr_kwargs["handshake_address"] == "tcp://127.0.0.1:26001"
    assert mgr_kwargs["omni_stage_id"] == 0
    assert mgr_kwargs["omni_coordinator_address"] == "tcp://127.0.0.1:26100"
    assert mgr_kwargs["omni_replica_base_id"] == 0

    engine_manager.monitor_engine_liveness.assert_called_once_with()
    engine_manager.shutdown.assert_called_once_with()


@pytest.mark.parametrize("devices", [None, "0,1"], ids=["inherited", "local-pool"])
def test_run_headless_llm_launches_one_manager_per_omni_dp_size_local(
    mocker: MockerFixture, devices: str | None
) -> None:
    """``--omni-dp-size-local=N`` must spawn N managers, each with its own
    master-assigned replica_id, and join all of them before returning."""
    from vllm_omni.config.omni_config import OmniStageRuntimeConfig
    from vllm_omni.engine.stage_engine_startup import StageRegistrationResponse

    stage_cfg = _make_stage_cfg(0, stage_type="llm")
    stage_cfg.runtime = OmniStageRuntimeConfig(devices=devices, num_replicas=3)
    stage_cfg.final_output_type = None
    parallel_config = SimpleNamespace(
        data_parallel_size_local=1,
        data_parallel_rank=0,
        data_parallel_rank_local=0,
        node_rank_within_dp=0,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(), parallel_config=parallel_config, needs_dp_coordinator=False, quant_config=None
    )
    manager_a = mocker.Mock()
    manager_b = mocker.Mock()

    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        return_value=_resolved(stage_cfg),
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.prepare_engine_environment")
    mocker.patch("vllm_omni.engine.stage_init_utils.load_omni_transfer_config_for_model", return_value=None)
    _patch_headless_deployment_id(mocker)
    mocker.patch(
        "vllm_omni.distributed.omni_connectors.utils.initialization.resolve_omni_kv_config_for_stage",
        return_value=(None, None, None),
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.get_stage_connector_spec", return_value={})
    mocker.patch("vllm_omni.engine.stage_init_utils.build_engine_args_dict", return_value={})
    # Keep build_vllm_config real: two local devices must be validated against
    # the local count, while the stage retains its three cluster-wide slots.
    mocker.patch(
        "vllm_omni.engine.stage_init_utils.OmniEngineArgs.create_engine_config",
        return_value=vllm_config,
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.Executor.get_class", return_value=object)
    mocker.patch(
        "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
        side_effect=[
            StageRegistrationResponse(
                handshake_address=f"tcp://127.0.0.1:2700{idx}",
                input_address=f"tcp://127.0.0.1:2710{idx}",
                output_address=f"tcp://127.0.0.1:2720{idx}",
                replica_id=idx,
                coordinator_router_address=None,
                deployment_id=_HEADLESS_DEPLOYMENT_ID,
            )
            for idx in (0, 1)
        ],
    )
    mock_manager_cls = mocker.patch(
        "vllm_omni.engine.stage_engine_core_proc_manager.StageEngineCoreProcManager",
        side_effect=[manager_a, manager_b],
    )
    mocker.patch("signal.signal")

    run_headless(_make_headless_args(stage_id=0, omni_dp_size_local=2))

    assert mock_manager_cls.call_count == 2
    assigned_ids = [call.kwargs["omni_replica_base_id"] for call in mock_manager_cls.call_args_list]
    assert assigned_ids == [0, 1]
    assert stage_cfg.runtime.num_replicas == 3

    # Multi-replica path joins the monitor threads instead of calling
    # ``monitor_engine_liveness`` synchronously on the main thread, but every
    # manager must still be shut down in the finally block.
    manager_a.shutdown.assert_called_once_with()
    manager_b.shutdown.assert_called_once_with()


def test_run_headless_diffusion_registers_and_spawns_proc(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Diffusion headless: registers as auto-assign, spawns a single
    ``StageDiffusionProc`` per local replica, and waits for it via
    ``multiprocessing.connection.wait``."""
    from vllm_omni.engine.stage_engine_startup import StageRegistrationResponse

    stage_cfg = _make_stage_cfg(1, stage_type="diffusion")
    key = "VLLM_OMNI_TEST_HEADLESS_ENV"
    monkeypatch.delenv(key, raising=False)
    stage_cfg.runtime = {"env": {key: "diffusion"}}
    od_config = mocker.Mock()
    proc = mocker.Mock(sentinel=object(), exitcode=0)
    proc.is_alive.return_value = False

    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        return_value=_resolved(stage_cfg),
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.prepare_engine_environment")
    mocker.patch("vllm_omni.engine.stage_init_utils.load_omni_transfer_config_for_model", return_value=None)
    _patch_headless_deployment_id(mocker)
    mocker.patch(
        "vllm_omni.distributed.omni_connectors.utils.initialization.resolve_omni_kv_config_for_stage",
        return_value=(None, None, None),
    )
    mocker.patch(
        "vllm_omni.engine.stage_init_utils.extract_legacy_stage_metadata",
        return_value=SimpleNamespace(stage_id=1, stage_type="diffusion"),
    )
    mock_inject = mocker.patch("vllm_omni.engine.stage_init_utils.inject_kv_stage_info")
    mocker.patch("vllm_omni.engine.stage_init_utils.build_diffusion_config", return_value=od_config)
    mock_register = mocker.patch(
        "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
        return_value=StageRegistrationResponse(
            handshake_address="tcp://127.0.0.1:26001",
            input_address="tcp://127.0.0.1:26002",
            output_address="tcp://127.0.0.1:26003",
            replica_id=0,
            coordinator_router_address="tcp://127.0.0.1:26100",
            deployment_id=_HEADLESS_DEPLOYMENT_ID,
        ),
    )
    fake_manager = SimpleNamespace(
        proc=proc,
        addresses=SimpleNamespace(
            inputs=["tcp://127.0.0.1:26002"],
            outputs=["tcp://127.0.0.1:26003"],
        ),
        shutdown=mocker.Mock(),
    )

    def launch(**kwargs):
        assert os.environ[key] == "diffusion"
        return fake_manager

    mock_manager = mocker.patch(
        "vllm_omni.diffusion.stage_diffusion_proc.StageDiffusionProcManager.launch_headless",
        side_effect=launch,
    )
    # Replace the blocking wait with one that returns the only proc's sentinel
    # immediately so the test does not hang.
    mocker.patch(
        "multiprocessing.connection.wait",
        side_effect=lambda sentinels: [sentinels[0]],
    )
    mocker.patch("signal.signal")

    run_headless(_make_headless_args(stage_id=1))

    assert key not in os.environ
    mock_inject.assert_called_once()
    assert mock_inject.call_args.args[0] is stage_cfg
    assert mock_inject.call_args.args[1] == 1
    assert mock_inject.call_args.args[2] == [stage_cfg]

    reg_kwargs = mock_register.call_args.kwargs
    assert reg_kwargs["omni_master_address"] == "127.0.0.1"
    assert reg_kwargs["omni_master_port"] == 26000
    assert reg_kwargs["omni_stage_id"] == 1
    assert reg_kwargs["omni_stage_config"] is stage_cfg
    assert reg_kwargs["replica_id"] is None
    assert "socket_ownership" not in reg_kwargs

    manager_kwargs = mock_manager.call_args.kwargs
    assert manager_kwargs["handshake_address"] == "tcp://127.0.0.1:26001"
    assert manager_kwargs["addresses"].inputs == ["tcp://127.0.0.1:26002"]
    assert manager_kwargs["addresses"].outputs == ["tcp://127.0.0.1:26003"]
    assert manager_kwargs["omni_coordinator_address"] == "tcp://127.0.0.1:26100"
    assert manager_kwargs["omni_stage_id"] == 1
    assert manager_kwargs["omni_replica_id"] == 0


def test_run_headless_generic_diffusion_launches_structured_stage(mocker: MockerFixture) -> None:
    """Headless resolution starts the typed stage through the real group launcher."""
    from vllm_omni.engine import stage_engine_startup as startup_module

    mocker.patch("vllm_omni.config.resolver.StageConfigFactory.create_from_model", return_value=None)
    mocker.patch(
        "vllm_omni.config.resolver._resolve_generic_diffusion_model_class",
        return_value=(True, "FakeDiffusionPipeline"),
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.prepare_engine_environment")
    mocker.patch.object(startup_module.stage_init_utils, "load_omni_transfer_config_for_model", return_value=None)
    _patch_headless_deployment_id(mocker, module=startup_module)
    mocker.patch.object(
        startup_module.initialization,
        "resolve_omni_kv_config_for_stage",
        return_value=(None, None, None),
    )
    captured: dict[str, Any] = {}
    od_config = SimpleNamespace()

    def _build_diffusion_config(model, stage_config, metadata):
        captured.update(model=model, stage_config=stage_config, metadata=metadata)
        return od_config

    def _launch_replica_group(**kwargs):
        captured.update(group_kwargs=kwargs)
        captured["manager"] = kwargs["launch_one"](0)

    def _launch_replica(**kwargs):
        captured.update(replica_kwargs=kwargs)
        return SimpleNamespace(exitcode=None)

    mocker.patch.object(startup_module.stage_init_utils, "build_diffusion_config", side_effect=_build_diffusion_config)
    mocker.patch.object(startup_module, "launch_headless_replica_group", side_effect=_launch_replica_group)
    mocker.patch.object(startup_module, "launch_headless_diffusion_replica", side_effect=_launch_replica)

    explicit_keys = frozenset(
        {
            "model",
            "stage_id",
            "omni_master_address",
            "omni_master_port",
            "worker_backend",
            "model_class_name",
            "num_gpus",
        }
    )
    args = _make_headless_args(
        explicit_keys=explicit_keys,
        model="generic-diffusion",
        model_class_name="FakeDiffusionPipeline",
        num_gpus=1,
    )

    run_headless(args)

    stage = captured["stage_config"]
    assert isinstance(stage, VllmOmniDiffusionStageConfig)
    assert captured["metadata"].stage_type == "diffusion"
    assert captured["metadata"].model_stage == "diffusion"
    assert captured["model"] == "generic-diffusion"
    assert captured["group_kwargs"]["stage_id"] == 0
    assert captured["group_kwargs"]["omni_dp_size_local"] == 1
    assert captured["group_kwargs"]["per_replica_devices"] == ["0"]
    assert captured["replica_kwargs"]["stage_config"] is stage
    assert captured["replica_kwargs"]["stage_id"] == 0
    assert captured["replica_kwargs"]["omni_master_address"] == "127.0.0.1"
    assert captured["replica_kwargs"]["omni_master_port"] == 26000
    assert captured["replica_kwargs"]["od_config"] is od_config
    assert stage.runtime_config.devices == "0"


def test_run_headless_diffusion_raises_on_nonzero_proc_exit(mocker: MockerFixture) -> None:
    """A diffusion replica that exits with a non-zero code must surface as a
    RuntimeError from ``run_headless`` (the head needs the signal to roll
    back its own stage init)."""
    from vllm_omni.engine.stage_engine_startup import StageRegistrationResponse

    stage_cfg = _make_stage_cfg(1, stage_type="diffusion")
    proc = mocker.Mock(sentinel=object(), exitcode=137, name="proc-stage1-rep0")
    proc.is_alive.return_value = False

    mocker.patch(
        "vllm_omni.config.resolver.resolve_omni_config",
        return_value=_resolved(stage_cfg),
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.prepare_engine_environment")
    mocker.patch("vllm_omni.engine.stage_init_utils.load_omni_transfer_config_for_model", return_value=None)
    _patch_headless_deployment_id(mocker)
    mocker.patch(
        "vllm_omni.distributed.omni_connectors.utils.initialization.resolve_omni_kv_config_for_stage",
        return_value=(None, None, None),
    )
    mocker.patch(
        "vllm_omni.engine.stage_init_utils.extract_legacy_stage_metadata",
        return_value=SimpleNamespace(stage_id=1, stage_type="diffusion"),
    )
    mocker.patch("vllm_omni.engine.stage_init_utils.inject_kv_stage_info")
    mocker.patch("vllm_omni.engine.stage_init_utils.build_diffusion_config", return_value=mocker.Mock())
    mocker.patch(
        "vllm_omni.engine.stage_engine_startup.register_stage_with_omni_master",
        return_value=StageRegistrationResponse(
            handshake_address="tcp://127.0.0.1:26001",
            input_address="tcp://127.0.0.1:26002",
            output_address="tcp://127.0.0.1:26003",
            replica_id=0,
            coordinator_router_address=None,
            deployment_id=_HEADLESS_DEPLOYMENT_ID,
        ),
    )
    mocker.patch(
        "vllm_omni.diffusion.stage_diffusion_proc.StageDiffusionProcManager.launch_headless",
        return_value=SimpleNamespace(proc=proc, shutdown=mocker.Mock()),
    )
    mocker.patch(
        "multiprocessing.connection.wait",
        side_effect=lambda sentinels: [sentinels[0]],
    )
    mocker.patch("signal.signal")

    with pytest.raises(RuntimeError, match=r"exited with code 137"):
        run_headless(_make_headless_args(stage_id=1))


@pytest.mark.parametrize("name", ["unfiltered_ns", "explicit_keys", "missing", "__dict__"])
def test_tracking_namespace_uninitialized_access_raises_attribute_error(name):
    namespace = object.__new__(TrackingNamespace)
    with pytest.raises(AttributeError):
        getattr(namespace, name)


@pytest.mark.parametrize("deep", [False, True])
def test_tracking_namespace_copy_preserves_tracking(deep):
    import copy

    namespace = TrackingNamespace(
        argparse.Namespace(model="example", api_server_count=2), frozenset({"api_server_count"})
    )
    restored = copy.deepcopy(namespace) if deep else copy.copy(namespace)
    assert restored.get_explicit_kwargs_dict() == {"api_server_count": 2}
    assert restored.model == "example"


def test_serve_parser_accepts_vae_spatial_temporal_chunk_size() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)
    args = parser.parse_args(["serve", "fake-model", "--omni"])
    assert args.vae_spatial_temporal_chunk_size is None
    assert "vae_spatial_temporal_chunk_size" not in args.get_explicit_kwargs_dict()
    args = parser.parse_args(["serve", "fake-model", "--omni", "--vae-spatial-temporal-chunk-size", "2"])
    assert args.get_explicit_kwargs_dict()["vae_spatial_temporal_chunk_size"] == 2


def test_serve_parser_accepts_vae_tile_runner_flags() -> None:
    parser = TrackingArgumentParser()
    subparsers = parser.add_subparsers(dest="subcommand")
    OmniServeCommand().subparser_init(subparsers)
    args = parser.parse_args(["serve", "fake-model", "--omni"])
    assert not hasattr(args, "vae_tile_batch_size")
    assert args.vae_tile_auto_batch is args.vae_tile_graph is False
    for flag in ("vae_tile_auto_batch", "vae_tile_graph"):
        option = flag.replace("_", "-")
        for prefix, enabled in (("--", True), ("--no-", False)):
            args = parser.parse_args(["serve", "fake-model", "--omni", "--vae-use-tiling", prefix + option])
            assert args.get_explicit_kwargs_dict()[flag] is enabled


def test_serve_parser_rejects_removed_shm_threshold_bytes() -> None:
    """``--shm-threshold-bytes`` has no reader left in the tree; the serve
    parser must reject it instead of accepting a value that is dropped."""
    args = _parse_serve_args(["serve", "fake-model", "--omni"])
    assert not hasattr(args, "shm_threshold_bytes")

    with pytest.raises(SystemExit):
        _parse_serve_args(["serve", "fake-model", "--omni", "--shm-threshold-bytes", "1048576"])


@pytest.mark.parametrize(
    "flags",
    [
        ["--data-parallel-size", "4"],
        ["--data-parallel-size-local", "2"],
        ["--data-parallel-address", "127.0.0.1"],
        ["--data-parallel-rpc-port", "13345"],
        ["--data-parallel-start-rank", "0"],
        ["--data-parallel-backend", "nccl"],
        ["--pipeline-parallel-size", "2"],
        ["--enable-expert-parallel"],
        ["--data-parallel-size", "4", "--enable-expert-parallel"],
    ],
)
def test_omni_rejects_vllm_parallelism_flags(flags: list[str], mocker: MockerFixture) -> None:
    """Under ``--omni`` parallelism comes from the per-stage YAML.

    The guard reads ``TrackingNamespace.explicit_keys``; it used to read
    ``_cli_explicit_keys``, an attribute that does not exist, so the
    ``getattr`` default made the whole check dead code and these flags were
    accepted and then propagated to every stage.
    """
    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    args = _parse_serve_args(["serve", "fake-model", "--omni", *flags])
    cmd = OmniServeCommand()
    with pytest.raises(ValueError, match="not supported under --omni"):
        cmd.validate(args)


def test_omni_parallelism_guard_names_only_the_flags_given(mocker: MockerFixture) -> None:
    """The error names the offending flags, not the whole blacklist."""
    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    args = _parse_serve_args(["serve", "fake-model", "--omni", "--enable-expert-parallel"])
    cmd = OmniServeCommand()
    with pytest.raises(ValueError) as excinfo:
        cmd.validate(args)
    message = str(excinfo.value)
    assert "--enable-expert-parallel" in message
    assert "--data-parallel-size" not in message


def test_parallelism_flags_still_allowed_without_omni(mocker: MockerFixture) -> None:
    """The guard is scoped to ``--omni``; plain vLLM serving keeps its flags."""
    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=False)
    mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    args = _parse_serve_args(["serve", "fake-model", "--data-parallel-size", "4"])
    OmniServeCommand().validate(args)


@pytest.mark.parametrize(
    "flags",
    [
        ["--data-parallel-size", "4"],
        ["--pipeline-parallel-size", "2"],
        ["--enable-expert-parallel"],
        ["--data-parallel-size", "4", "--pipeline-parallel-size", "2"],
    ],
)
def test_omni_diffusion_keeps_parallelism_flags(flags: list[str], mocker: MockerFixture) -> None:
    """Diffusion single-stage serving consumes these flags from the CLI.

    ``StageConfigFactory.create_default_diffusion`` resolves
    ``data_parallel_size`` / ``pipeline_parallel_size`` / ``enable_expert_parallel``
    from the same kwargs, so the stage-based guard must not fire for diffusion.
    """
    mocker.patch("vllm_omni.diffusion.utils.hf_utils.is_diffusion_model", return_value=True)
    validate_llm = mocker.patch("vllm_omni.entrypoints.cli.serve.validate_parsed_serve_args")

    args = _parse_serve_args(["serve", "fake-diffusion-model", "--omni", *flags])
    OmniServeCommand().validate(args)
    validate_llm.assert_not_called()
