# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Omni serve command for vLLM-Omni.

Supports both multi-stage LLM models (e.g., Qwen2.5-Omni) and
diffusion models (e.g., Qwen-Image) through the same CLI interface.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
from collections.abc import Mapping
from types import FrameType
from typing import TYPE_CHECKING, Any, cast

import uvloop
from vllm.entrypoints.cli.types import CLISubcommand
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.common.startup import VLLM_SUBCMD_PARSER_EPILOG
from vllm.logger import init_logger
from vllm.utils.argparse_utils import FlexibleArgumentParser

from vllm_omni.config.watermarking import WATERMARK_CONFIG_EXAMPLE, WatermarkConfig
from vllm_omni.diffusion.registry import resolve_native_single_file
from vllm_omni.engine.arg_utils import FRONTEND_ONLY_ID_FILTER, is_frontend_only
from vllm_omni.entrypoints.api_server_shared_dir import (
    create_api_server_shared_dir,
    remove_api_server_shared_dir,
)
from vllm_omni.entrypoints.cli.additional_config_guard import misplaced_omni_fields
from vllm_omni.entrypoints.cli.logo import log_logo
from vllm_omni.entrypoints.openai.api_server import (
    omni_run_server,
    run_omni_api_server_worker_proc,
)
from vllm_omni.entrypoints.utils import mark_serve_cli_args, parse_stage_overrides, prepare_stage_config_inputs
from vllm_omni.utils.tracking_parser import TrackingArgumentParser, TrackingNamespace

if TYPE_CHECKING:
    from vllm.v1.utils import APIServerProcessManager

    from vllm_omni.engine.stage_runtime import StageEngineLaunch, StageRuntime

logger = init_logger(__name__)

DESCRIPTION = """Launch a local OpenAI-compatible API server to serve Omni models
via HTTP. Supports both multi-stage LLM models and diffusion models.

The server automatically detects the model type:
- LLM models: Served via /v1/chat/completions endpoint
- Diffusion models: Served via /v1/images/generations endpoint

Examples:
  # Start an Omni LLM server
  vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091

  # Start a diffusion model server
  vllm serve Qwen/Qwen-Image --omni --port 8091

Search by using: `--help=<ConfigGroup>` to explore options by section (e.g.,
--help=OmniConfig)
  Use `--help=all` to show all available flags at once.
"""

_WATERMARK_CONFIG_HELP = f"JSON watermark configuration. Example: {WATERMARK_CONFIG_EXAMPLE}."


def _parse_stage_overrides(value: str) -> dict[str, dict[str, Any]]:
    """Adapt shared stage-override validation to argparse's error type."""
    try:
        parsed = parse_stage_overrides(value, filter_deploy_fields=False)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if parsed is None:
        raise argparse.ArgumentTypeError("--stage-overrides requires a JSON object")
    return parsed


def _parse_stage_id(value: str) -> int:
    """Parse `--stage-id` as a non-negative int, or `none` (no local stage) as `FRONTEND_ONLY_ID_FILTER`."""
    if value.lower() == "none":
        return FRONTEND_ONLY_ID_FILTER
    msg = f"Stage ID must be a non-negative integer or 'none', got {value!r}"
    try:
        stage_id = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(msg) from exc
    if stage_id < 0:
        raise argparse.ArgumentTypeError(msg)
    return stage_id


def _nonneg_finite_float(value: str) -> float:
    """Argparse type for finite, non-negative floats (rejects nan/inf)."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError(f"must be a finite non-negative number, got {value!r}")
    return parsed


def _json_object(value: str) -> dict[str, object]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"must be valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return parsed


def _parse_watermark_config(value: str) -> WatermarkConfig:
    """Parse a watermark config from the CLI."""
    try:
        config = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(_WATERMARK_CONFIG_HELP) from exc
    if not isinstance(config, Mapping):
        raise argparse.ArgumentTypeError(_WATERMARK_CONFIG_HELP)
    try:
        return WatermarkConfig.from_dict(config)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _omni_diffusion_field_names() -> tuple[frozenset[str], frozenset[str]]:
    """Return Omni field names for the top level and for nested ``parallel_config``.

    A key named after any Omni diffusion field is misplaced in either place;
    the nested set is intentionally the union, so ``parallel_config.vae_use_tiling``
    is reported too.
    """
    from dataclasses import fields

    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig

    parallel_fields = frozenset(config_field.name for config_field in fields(DiffusionParallelConfig))
    top_level_fields = frozenset(config_field.name for config_field in fields(OmniDiffusionConfig)) | parallel_fields
    nested_fields = top_level_fields | parallel_fields
    return top_level_fields, nested_fields


def _warn_on_misplaced_omni_config(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
) -> None:
    """Warn when ``--additional-config`` names Omni diffusion fields.

    ``--additional-config`` is forwarded unchanged to the platform plugin via
    ``VllmConfig.additional_config``. It is not an overlay for Omni's diffusion
    configuration, so a key such as ``vae_patch_parallel_size`` is accepted by
    the parser but never reaches ``DiffusionParallelConfig``.
    """
    additional_config = getattr(args, "additional_config", None)
    if not isinstance(additional_config, Mapping) or not additional_config:
        return

    top_level_fields, parallel_fields = _omni_diffusion_field_names()

    paths = misplaced_omni_fields(
        additional_config,
        top_level_fields=top_level_fields,
        parallel_fields=parallel_fields,
    )
    if not paths:
        return

    flag_by_dest: dict[str, str] = {}
    if parser is not None:
        for action in parser._actions:
            long_options = [option for option in action.option_strings if option.startswith("--")]
            if long_options:
                flag_by_dest.setdefault(action.dest, long_options[0])

    suggestions = []
    for path in paths:
        flag = flag_by_dest.get(path.rsplit(".", maxsplit=1)[-1])
        suggestions.append(f"{path} -> {flag}" if flag is not None else f"{path} -> stage/deploy config")

    logger.warning(
        "--additional-config is forwarded to the platform plugin and does not "
        "configure Omni diffusion options. These fields have no effect there: "
        "%s.",
        "; ".join(suggestions),
    )


def _ensure_vllm_platform():
    """Ensure vLLM's current_platform is valid before arg parsing.

    Upstream vLLM's argument parser now instantiates DeviceConfig during
    ``make_arg_parser``, which requires a resolved platform with a non-empty
    ``device_type``.  In some environments (e.g. editable installs with
    broken package metadata), vLLM's own platform auto-detection may fail
    and fall back to ``UnspecifiedPlatform``.  When that happens, use the
    Omni platform (which has its own detection logic) as a drop-in
    replacement so that argument parsing succeeds.
    """
    from vllm import platforms as vllm_platforms

    if vllm_platforms.current_platform.is_unspecified():
        from vllm_omni.platforms import current_omni_platform

        if not current_omni_platform.is_unspecified():
            vllm_platforms.current_platform = current_omni_platform
            logger.debug(
                "Replaced vLLM UnspecifiedPlatform with omni platform %s",
                type(current_omni_platform).__name__,
            )
        else:
            from vllm.platforms.cpu import CpuPlatform

            vllm_platforms.current_platform = CpuPlatform()
            logger.debug(
                "Both vLLM and omni platforms are unspecified, falling back to CpuPlatform for arg parsing",
            )


class OmniServeCommand(CLISubcommand):
    """The `serve` subcommand for the vLLM CLI."""

    name = "serve"
    # Parser stashed at subparser_init so ``cmd`` can resolve each user-typed
    # flag to its real ``dest`` via the parser's action table.
    _parser: TrackingArgumentParser

    @staticmethod
    def cmd(args: TrackingNamespace) -> None:
        mark_serve_cli_args(args)
        if not os.environ.get("VLLM_DISABLE_LOG_LOGO"):
            os.environ["VLLM_DISABLE_LOG_LOGO"] = "1"
            log_logo()

        # If model is specified in CLI (as positional arg), it takes precedence
        if hasattr(args, "model_tag") and args.model_tag is not None:
            args.model = args.model_tag

        # Argument converters can run more than once in the tracking parser.
        # Filter and warn once before any API workers receive the overrides.
        if (stage_overrides := getattr(args, "stage_overrides", None)) is not None:
            args.stage_overrides = parse_stage_overrides(stage_overrides)

        if getattr(args, "no_guardrails", False):
            existing = getattr(args, "model_config", None)
            model_config = dict(existing) if isinstance(existing, dict) else {}
            model_config["guardrails"] = False
            args.model_config = model_config
            explicit_keys = getattr(args, "explicit_keys", None)
            if explicit_keys is not None:
                # --no-guardrails is a CLI-only alias, not a diffusion engine arg.
                args.explicit_keys = (explicit_keys - {"no_guardrails"}) | {"model_config"}

        if args.headless:
            run_headless(args)
        elif (getattr(args, "api_server_count", None) or 1) > 1:
            run_multi_api_server_omni(args)
        else:
            uvloop.run(omni_run_server(args))

    def validate(self, args: argparse.Namespace) -> None:
        idle_timeout = getattr(args, "idle_sleep_timeout", None)
        if idle_timeout is not None:
            if not math.isfinite(idle_timeout) or idle_timeout <= 0:
                raise ValueError("--idle-sleep-timeout must be finite and positive")
            if args.headless or args.stage_id is not None or (getattr(args, "api_server_count", None) or 1) != 1:
                raise ValueError("--idle-sleep-timeout requires one frontend with the full local pipeline")
        # Only the head owns stage-metric collection; API statistics default on.
        if (
            not bool(getattr(args, "headless", False))
            and not bool(getattr(args, "disable_log_stats", False))
            and not bool(getattr(args, "collect_stage_metrics", True))
        ):
            raise ValueError(
                "--no-collect-stage-metrics requires --disable-log-stats when statistics logging is enabled"
            )

        # Without a master, --stage-id N serves only stage N with the frontend,
        # which should only be used for Run requests. A master must be set for
        # remote stages and extra local replicas.
        has_master = args.omni_master_address is not None and args.omni_master_port is not None
        needs_master = is_frontend_only(args.stage_id) or args.omni_dp_size_local != 1
        if args.stage_id is not None and needs_master and not has_master:
            raise ValueError(
                "--stage-id none or --omni-dp-size-local != 1 require --omni-master-address and "
                "--omni-master-port to be set"
            )
        if args.headless and is_frontend_only(args.stage_id):
            raise ValueError("--stage-id none cannot be used with --headless")

        # Require an explicit model under --omni. ``args.model`` always carries
        # vLLM's ModelConfig default (``Qwen/Qwen3-0.6B``), so an omit is silent:
        # the default text LLM is routed into the diffusion stage and startup
        # crashes deep in the diffusion worker with a confusing registry error.
        # Fail fast instead.
        #
        # The model must come from the CLI -- positionally
        # (``vllm serve <model> --omni``) or via ``--model``. A deploy YAML
        # (``--deploy-config``) is NOT a model source: it carries per-stage
        # engine args only, and the checkpoint is always threaded in from
        # ``args.model`` (see
        # ``load_and_resolve_stage_configs``, which takes ``model`` as its first
        # argument). Treating its mere presence as "model provided" let
        # ``vllm serve --omni --deploy-config <cfg>`` slip through with the
        # default model and reproduce the very crash this guard prevents. See
        # https://github.com/vllm-project/vllm-omni/issues/4158.
        if getattr(args, "omni", False):
            explicit_keys = getattr(args, "explicit_keys", None) or frozenset()
            # Resolve the model the user actually supplied on the CLI. A
            # positional ``model_tag`` takes precedence (``cmd`` later copies it
            # onto ``args.model``); otherwise ``--model`` counts only when it was
            # explicitly passed. An empty/whitespace value (e.g. ``--model
            # "$MODEL"`` with ``MODEL`` unset) is treated as "not provided" so it
            # fails here with a clear message instead of the same confusing
            # downstream crash.
            model_tag = getattr(args, "model_tag", None)
            if model_tag is not None:
                explicit_model = model_tag
            elif "model" in explicit_keys:
                explicit_model = getattr(args, "model", None)
            else:
                explicit_model = None
            model_provided = explicit_model is not None and str(explicit_model).strip() != ""
            if not model_provided:
                raise ValueError(
                    "`vllm serve --omni` requires an explicit model. Pass it "
                    "positionally (`vllm serve <model> --omni`) or via `--model`. "
                    "`--deploy-config` carries per-stage engine args only and "
                    "does not supply a model; without an "
                    "explicit model, vLLM's default (Qwen/Qwen3-0.6B) is selected "
                    "and routed into the diffusion stage, which fails with a "
                    "confusing diffusion-registry error."
                )

        # --omni-replica-address is only consulted in run_headless(); reject it
        # on the head so a misconfigured launch fails loudly instead of being
        # silently ignored.
        if getattr(args, "omni_replica_address", None) is not None and not args.headless:
            raise ValueError("--omni-replica-address requires --headless to be set")

        api_server_count = getattr(args, "api_server_count", None)
        if api_server_count is not None and api_server_count < 1 and not args.headless:
            raise ValueError("--api-server-count must be >= 1 unless --headless is set")
        if getattr(args, "duplex_capacity_routing", False):
            if (api_server_count or 1) < 2 or os.name != "posix":
                raise ValueError("--duplex-capacity-routing requires multiple local API workers on Unix")
            if getattr(args, "duplex_engine_backend_as_process", False):
                raise ValueError("--duplex-capacity-routing requires the in-process duplex engine")
        if args.headless and api_server_count is not None and api_server_count > 0:
            raise ValueError("--api-server-count cannot be used with --headless")
        if api_server_count is not None and api_server_count > 1:
            distributed_args = (
                "stage_id",
                "omni_master_address",
                "omni_master_port",
                "omni_replica_address",
            )
            if any(getattr(args, name, None) is not None for name in distributed_args):
                raise ValueError(
                    "--api-server-count > 1 cannot be combined with stage-based "
                    "or distributed stage arguments (--stage-id/--omni-master-* / "
                    "--omni-replica-address)"
                )
            if getattr(args, "omni_dp_size_local", 1) != 1:
                raise ValueError("--api-server-count > 1 requires --omni-dp-size-local=1")
            if getattr(args, "worker_backend", "multi_process") != "multi_process":
                raise ValueError("--api-server-count > 1 requires --worker-backend=multi_process")
            if getattr(args, "enable_fault_tolerance", False):
                raise ValueError("--api-server-count > 1 cannot be combined with --enable-fault-tolerance")
            if getattr(args, "enable_elastic_ep", False):
                raise ValueError("--api-server-count > 1 cannot be combined with --enable-elastic-ep")
            if getattr(args, "enable_sleep_mode", False):
                raise ValueError("--api-server-count > 1 cannot be combined with --enable-sleep-mode")
            from vllm import envs as vllm_envs

            if getattr(vllm_envs, "VLLM_ALLOW_RUNTIME_LORA_UPDATING", False):
                raise ValueError("--api-server-count > 1 cannot be combined with VLLM_ALLOW_RUNTIME_LORA_UPDATING")

        # --omni-dp-size-local is process-local. A value other than 1 only
        # makes sense when this process owns a stage (head or headless).
        omni_dp_size_local = getattr(args, "omni_dp_size_local", None)
        if omni_dp_size_local is not None:
            if omni_dp_size_local < 1:
                raise ValueError(f"--omni-dp-size-local must be >= 1, got {omni_dp_size_local}")
            if omni_dp_size_local != 1 and (args.stage_id is None or is_frontend_only(args.stage_id)):
                raise ValueError("--omni-dp-size-local != 1 requires a numeric --stage-id")

        # vLLM CLI args that omni does not honor: parallelism comes from the
        # per-stage YAML (parallel_config:, enable_expert_parallel:) and the
        # process-local replica count from --omni-dp-size-local. Passing the
        # vLLM equivalents on the command line would silently disagree with
        # those sources of truth, so reject them at parse time.
        if getattr(args, "omni", False):
            _warn_on_misplaced_omni_config(args, getattr(self, "_parser", None))

            explicit_cli_keys: set[str] = getattr(args, "_cli_explicit_keys", set()) or set()
            prohibited_with_omni: dict[str, str] = {
                "data_parallel_size": "--data-parallel-size",
                "data_parallel_size_local": "--data-parallel-size-local",
                "data_parallel_address": "--data-parallel-address",
                "data_parallel_rpc_port": "--data-parallel-rpc-port",
                "data_parallel_start_rank": "--data-parallel-start-rank",
                "data_parallel_backend": "--data-parallel-backend",
                "enable_expert_parallel": "--enable-expert-parallel",
            }
            offenders = sorted(flag for dest, flag in prohibited_with_omni.items() if dest in explicit_cli_keys)
            if offenders:
                raise ValueError(
                    "The following CLI args are not supported under --omni: "
                    f"{', '.join(offenders)}. Configure parallelism through the "
                    "per-stage YAML (`--deploy-config`) "
                    "and replica count via the per-stage `num_replicas` config field "
                    "(single-runtime) or `--omni-dp-size-local` (headless / multi-runtime)."
                )

        lora_backend = getattr(args, "lora_backend", None)
        lora_path = getattr(args, "lora_path", None)
        if lora_backend == "distill" and not lora_path:
            raise ValueError("--lora-backend distill requires --lora-path")
        if (lora_backend or "peft") == "peft" and isinstance(lora_path, list) and len(lora_path) > 1:
            raise ValueError("--lora-backend peft accepts only one startup LoRA path")

        # --omni-lb-policy is validated against the LoadBalancingPolicy enum.
        omni_lb_policy = getattr(args, "omni_lb_policy", None)
        if omni_lb_policy is not None:
            from vllm_omni.distributed.omni_coordinator import LoadBalancingPolicy

            try:
                LoadBalancingPolicy(omni_lb_policy)
            except ValueError as exc:
                valid = ", ".join(p.value for p in LoadBalancingPolicy)
                raise ValueError(f"--omni-lb-policy={omni_lb_policy!r} is not one of: {valid}") from exc

        omni_heartbeat_timeout = getattr(args, "omni_heartbeat_timeout", None)
        if omni_heartbeat_timeout is not None and omni_heartbeat_timeout <= 0:
            raise ValueError(f"--omni-heartbeat-timeout must be > 0, got {omni_heartbeat_timeout}")

        # Skip validation for diffusion models as they have different requirements
        from vllm_omni.diffusion.utils.hf_utils import is_diffusion_model

        model = getattr(args, "model_tag", None) or getattr(args, "model", None)
        revision = getattr(args, "revision", None)
        native_single_file = resolve_native_single_file(getattr(args, "model_class_name", None))
        if model and (
            (native_single_file is not None and os.path.isfile(model)) or is_diffusion_model(model, revision=revision)
        ):
            if api_server_count is not None and api_server_count > 1:
                raise ValueError("--api-server-count > 1 is not supported for diffusion models")
            logger.info("Detected diffusion model: %s", model)
            return
        validate_parsed_serve_args(args)

    def subparser_init(self, subparsers: argparse._SubParsersAction) -> FlexibleArgumentParser:
        serve_parser = subparsers.add_parser(
            self.name,
            description=DESCRIPTION,
            usage="vllm serve [model_tag] --omni [options]",
        )

        _ensure_vllm_platform()
        serve_parser = make_arg_parser(serve_parser)
        if not isinstance(serve_parser, TrackingArgumentParser):
            raise TypeError("Omni serve requires a TrackingArgumentParser")
        serve_parser.epilog = VLLM_SUBCMD_PARSER_EPILOG.format(subcmd=self.name)

        # Create OmniConfig argument group for omni-related parameters
        # This ensures the parameters appear in --help output
        omni_config_group = serve_parser.add_argument_group(
            title="OmniConfig", description="Configuration for vLLM-Omni multi-stage and diffusion models."
        )

        omni_config_group.add_argument(
            "--omni",
            action="store_true",
            help="Enable vLLM-Omni mode for multi-modal and diffusion models",
        )
        omni_config_group.add_argument(
            "--disable-websocket-compression",
            action="store_true",
            default=False,
            help="Disable per-message deflate for all WebSocket routes on this server. "
            "Useful for already-compressed video streams, including browser clients.",
        )
        omni_config_group.add_argument(
            "--video-output-warmup",
            type=str,
            default=None,
            metavar="REQUEST_JSON",
            help="Run a streaming video session.start JSON file before HTTP startup. "
            "Requires explicit num_frames and no playback pacing. Disabled when omitted.",
        )
        omni_config_group.add_argument(
            "--video-output-warmup-timeout",
            type=float,
            default=180.0,
            metavar="SECONDS",
            help="Generation/encoding deadline for --video-output-warmup (default: 180 seconds). "
            "A failure or timeout aborts server startup.",
        )
        serve_parser.maybe_override_argument(
            omni_config_group,
            "--watermark-config",
            argument_type=_parse_watermark_config,
            default=None,
            help=_WATERMARK_CONFIG_HELP,
        )

        omni_config_group.add_argument(
            "--idle-sleep-timeout",
            type=float,
            default=None,
            metavar="SECONDS",
            help="Automatically sleep idle stages at level 1; omitted disables the policy.",
        )
        try:
            omni_config_group.add_argument(
                "--enable-sleep-mode",
                action="store_true",
                default=False,
                help="Enable GPU memory pool for sleep mode.",
            )
        except argparse.ArgumentError:
            pass

        omni_config_group.add_argument(
            "--task-type",
            type=str,
            default=None,
            help="Model-defined startup task type. The selected model validates "
            "supported values; for example, TTS models accept CustomVoice, "
            "VoiceDesign, or Base, while diffusion models may use it to select "
            "task-specific weights. If omitted, the model default is used.",
        )
        # Forced aligner / word timestamps. Either flag opts in (--forced-aligner-config
        # alone works when its YAML sets the model); heavier knobs live in that YAML.
        omni_config_group.add_argument(
            "--forced-aligner",
            type=str,
            default=None,
            help=(
                "Enable streaming TTS word timestamps via a forced aligner. "
                "Pass the aligner model path/name, e.g. 'Qwen/Qwen3-ForcedAligner-0.6B'. "
                "Disabled when omitted."
            ),
        )
        omni_config_group.add_argument(
            "--forced-aligner-config",
            type=str,
            default=None,
            help=(
                "Optional YAML file for forced aligner settings (model, runner, "
                "gpu_memory_utilization, dtype, max_model_len). The --forced-aligner "
                "flag, when set, overrides the YAML model field."
            ),
        )
        omni_config_group.add_argument(
            "--forced-aligner-device",
            type=str,
            default=None,
            help="Device(s) for the forced-aligner stage (e.g. '2'). Defaults to "
            "sharing an existing stage's GPU when unset.",
        )
        omni_config_group.add_argument(
            "--deploy-config",
            type=str,
            default=None,
            help="Path to a deploy config YAML (new format with stages/engine_args).",
        )
        omni_config_group.add_argument(
            "--duplex-capacity-routing",
            action="store_true",
            help="Route new duplex sessions to local API workers using their recent admission capacity.",
        )
        omni_config_group.add_argument(
            "--duplex-engine-backend-as-process",
            action="store_true",
            help="Run the duplex runtime in a separate process to isolate the frontend GIL; serves sessions only.",
        )
        omni_config_group.add_argument(
            "--strategy-config",
            type=str,
            default=None,
            help="Path to a composable-parallel strategy.yaml. Only applies to "
            "registry-based models (e.g. qwen2_5_omni): its derived parallel sizing "
            "is overlaid onto the registry-merged stages before per-stage engine "
            "args are built.",
        )
        omni_config_group.add_argument(
            "--stage-overrides",
            type=_parse_stage_overrides,
            default=None,
            help="Per-stage JSON overrides. Example: "
            '\'{"0": {"gpu_memory_utilization": 0.8}, "2": {"enforce_eager": true}}\'',
        )
        omni_config_group.add_argument(
            "--async-chunk",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Override the deploy YAML's ``async_chunk:`` bool. Unset leaves the YAML value in force.",
        )
        omni_config_group.add_argument(
            "--stage-id",
            type=_parse_stage_id,
            default=None,
            help=(
                "Select and launch a single stage by stage_id. Pass 'none' on the "
                "head to launch no local stage (API server + orchestrator only). "
                "Without --omni-master-address, the server runs only this stage "
                "and serves /v1/run calls for it."
            ),
        )
        omni_config_group.add_argument(
            "--replica-id",
            type=int,
            default=None,
            help=(
                "Deprecated and ignored — replica ids are auto-assigned by the "
                "master server. Specifying this flag prints a warning and has "
                "no effect."
            ),
        )
        omni_config_group.add_argument(
            "--stage-init-timeout",
            type=int,
            default=300,
            help=(
                "The timeout for initializing a single stage in seconds (default: 300). "
                "Headless stages also use a positive value to wait for the master's deployment ID."
            ),
        )
        omni_config_group.add_argument(
            "--init-timeout",
            type=int,
            default=600,
            help="The timeout for initializing the stages.",
        )
        omni_config_group.add_argument(
            "--parallel-stage-init",
            action="store_true",
            default=False,
            help=(
                "Initialize stages that share a GPU concurrently instead of one after another, "
                "on GPUs dedicated to this deployment. See docs/configuration/gpu_memory_utilization.md."
            ),
        )
        omni_config_group.add_argument(
            "--log-stats",
            action="store_true",
            help="Enable logging the stats.",
        )
        omni_config_group.add_argument(
            "--collect-stage-metrics",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=(
                "Collect per-request stage diagnostics. Enabled by default; "
                "use --no-collect-stage-metrics with --disable-log-stats to skip diagnostics "
                "while preserving completion and usage metadata."
            ),
        )
        omni_config_group.add_argument(
            "--log-file",
            type=str,
            default=None,
            help="The path to the log file.",
        )
        omni_config_group.add_argument(
            "--batch-timeout",
            type=int,
            default=10,
            help="The timeout for the batch.",
        )
        omni_config_group.add_argument(
            "--worker-backend",
            type=str,
            default="multi_process",
            choices=["multi_process", "ray"],
            help="The backend to use for stage workers.",
        )
        omni_config_group.add_argument(
            "--ray-address",
            type=str,
            default=None,
            help="The address of the Ray cluster to connect to.",
        )
        omni_config_group.add_argument(
            "--omni-master-address",
            "-oma",
            type=str,
            help="Hostname or IP address of the Omni orchestrator (master).",
        )
        omni_config_group.add_argument(
            "--omni-master-port",
            "-omp",
            type=int,
            help="Port of the Omni orchestrator (master).",
        )
        omni_config_group.add_argument(
            "--omni-replica-address",
            "-ora",
            type=str,
            default=None,
            help=(
                "Local bind address (this host's IP) that the headless stage "
                "advertises to the Omni master for its handshake/input/output "
                "ZMQ sockets. If unset, auto-detected via a UDP-connect "
                "routing probe against --omni-master-address. Override only "
                "when the auto-detected IP is wrong (e.g. multi-NIC host "
                "where the master is reachable on the wrong interface)."
            ),
        )
        omni_config_group.add_argument(
            "--omni-dp-size-local",
            type=int,
            default=1,
            help=(
                "Number of stage replicas this runtime launches locally for its "
                "own --stage-id. Process-local: head and every headless invocation "
                "read their own copy; values may differ across invocations. "
                "Requires --stage-id to be set when not equal to 1."
            ),
        )
        omni_config_group.add_argument(
            "--omni-lb-policy",
            type=str,
            default="random",
            choices=["random", "round-robin", "least-queue-length"],
            help=(
                "Per-stage load-balancing policy used by the head's StagePool to "
                "route requests across UP replicas. Only consulted on the head runtime."
            ),
        )
        omni_config_group.add_argument(
            "--omni-heartbeat-timeout",
            type=float,
            default=30.0,
            help=(
                "Seconds before an unreporting replica is marked ERROR in the "
                "OmniCoordinator. Only consulted on the head runtime."
            ),
        )

        # Diffusion model specific arguments
        omni_config_group.add_argument(
            "--num-gpus",
            type=int,
            default=None,
            help="Number of GPUs to use for diffusion model inference.",
        )
        omni_config_group.add_argument(
            "--model-class-name",
            dest="model_class_name",
            type=str,
            default=None,
            help="Override the diffusion pipeline class name (e.g. LTX2Pipeline).",
        )
        omni_config_group.add_argument(
            "--diffusion-load-format",
            dest="diffusion_load_format",
            type=str,
            default=None,
            choices=["default", "custom_pipeline", "dummy", "diffusers"],
            help=(
                "How to load the diffusion pipeline: native/registry (default), "
                "custom_pipeline, dummy, or diffusers for the HF diffusers adapter."
            ),
        )
        omni_config_group.add_argument(
            "--controlnet-model-path",
            type=str,
            default=None,
            help="Local original MiniMax H3 Fun ControlNet Union safetensors checkpoint.",
        )
        omni_config_group.add_argument(
            "--hsdp-weight-load-strategy",
            choices=["full", "pre_sharded"],
            default=None,
            help=(
                "HSDP checkpoint loading strategy: 'full' loads then shards; "
                "'pre_sharded' reads rank-local checkpoint slices and supports block-local "
                "postprocessing on opted-in models."
            ),
        )
        omni_config_group.add_argument(
            "--lora-path",
            type=str,
            nargs="+",
            default=None,
            help=(
                "LoRA checkpoint path(s) loaded when the diffusion server starts. "
                "The distill backend accepts one file per pipeline transformer."
            ),
        )
        omni_config_group.add_argument(
            "--lora-backend",
            type=str,
            choices=["peft", "distill"],
            default=None,
            help=(
                "Diffusion LoRA loading backend. 'distill' fuses checkpoint files "
                "into the base model at server startup; 'peft' uses the adapter manager."
            ),
        )
        omni_config_group.add_argument(
            "--lora-application",
            choices=["runtime", "merged", "startup-merge"],
            default=None,
            help=("Apply runtime LoRA, a merged policy, or fixed startup fusion before quantization."),
        )
        omni_config_group.add_argument(
            "--lora-scale",
            type=float,
            default=None,
            help=(
                "Multiplier on top of a startup PEFT LoRA's own alpha/rank scaling; "
                "effective strength = lora_scale * lora_alpha / r. Pass the same "
                "value the reference framework uses (e.g. LightX2V's --lora-scale), "
                "not the pre-multiplied scale * alpha / rank. Distilled LoRAs are "
                "fused at their checkpoint scale."
            ),
        )
        omni_config_group.add_argument(
            "--enable-moe-lora",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Opt in to MoE expert LoRA before model load. Required for "
                "request-time expert adapters when no startup --lora-path is set. "
                "Use --no-enable-moe-lora to override a stage YAML opt-in back to off. "
                "On XPU this flag alone does not install LoRAConfig; pass a startup "
                "--lora-path. Default leaves MoE kernel selection to vLLM."
            ),
        )
        omni_config_group.add_argument(
            "--diffusion-compile-granularity",
            choices=["regional", "full"],
            default=None,
            help=(
                "Compilation scope for the generic diffusion model runner. "
                "'regional' compiles repeated blocks (default); 'full' compiles the whole transformer and is "
                "incompatible with HSDP, sequence parallelism, CPU offload, layerwise offload, and "
                "--diffusion-attention-schedule profiles."
            ),
        )
        omni_config_group.add_argument(
            "--diffusion-compile-dynamic",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Use dynamic shapes for the selected generic diffusion compile scope. "
                "Disable for fixed-shape workloads with --no-diffusion-compile-dynamic."
            ),
        )
        omni_config_group.add_argument(
            "--enable-cuda-graph-decode",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Capture fixed-shape KV-cache decode steps into CUDA graphs on models that implement them "
                "(currently Qwen-Image-2.1). Independent of compilation_config.cudagraph_mode; "
                "disable with --no-enable-cuda-graph-decode. --enforce-eager also disables it."
            ),
        )
        omni_config_group.add_argument(
            "--cuda-graph-persistent-decode",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Retain captured KV-cache decode-graph entries across requests on models that implement "
                "them (currently Qwen-Image-2.1), so a repeated request key replays without recapture. "
                "Off by default: retention trades VRAM (one prefix K/V copy per retained entry, bounded "
                "by the transformer's cuda_graph_max_decode_graphs LRU cap on entries, not bytes) for "
                "recapture latency. Requires --enable-cuda-graph-decode; disable with "
                "--no-cuda-graph-persistent-decode."
            ),
        )
        omni_config_group.add_argument(
            "--enable-cfg-batching",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Run the positive and negative classifier-free-guidance branches as one batched "
                "denoiser call when CFG is not split across ranks, on pipelines that support it. "
                "Off by default. Not used with cfg-parallel or a cache backend."
            ),
        )
        omni_config_group.add_argument(
            "--fa-deterministic",
            dest="fa_deterministic",
            action="store_true",
            default=False,
            help=(
                "Request FlashAttention deterministic=True on the local FLASH_ATTN dense path. "
                "Slower than the library default deterministic=False; intended for accuracy CI. "
                "Serving default remains non-deterministic."
            ),
        )
        omni_config_group.add_argument(
            "--diffusers-load-kwargs",
            dest="diffusers_load_kwargs",
            type=json.loads,
            default="{}",
            help=(
                "JSON object passed to DiffusionPipeline.from_pretrained()."
                "It overrides corresponding parameters in the standard vLLM-Omni interface."
                '(e.g. \'{"use_safetensors": true, "variant": "fp16"}\').'
            ),
        )
        omni_config_group.add_argument(
            "--diffusers-call-kwargs",
            dest="diffusers_call_kwargs",
            type=json.loads,
            default="{}",
            help=(
                "JSON object passed to pipeline.__call__(). "
                "Useful for model-specific sampling parameters not covered by the vLLM-Omni interface."
                "During request time, it is overridden by corresponding parameters in the vLLM-Omni interface."
                '(e.g. \'{"num_inference_steps": 30, "guidance_scale": 7.5}\').'
            ),
        )
        omni_config_group.add_argument(
            "--custom-pipeline-args",
            dest="custom_pipeline_args",
            type=json.loads,
            default=None,
            help=(
                "JSON object passed to native/custom diffusion pipelines. "
                'Only args containing "pipeline_class" trigger custom pipeline re-initialization.'
            ),
        )
        omni_config_group.add_argument(
            "--usp",
            "--ulysses-degree",
            dest="ulysses_degree",
            type=int,
            default=None,
            help="Ulysses Sequence Parallelism degree for diffusion models. "
            "Equivalent to setting DiffusionParallelConfig.ulysses_degree.",
        )
        omni_config_group.add_argument(
            "--ulysses-mode",
            type=str,
            default="strict",
            choices=["strict", "advanced_uaa"],
            help="Ulysses sequence-parallel mode for diffusion models. "
            "'strict' keeps the original divisibility requirements; "
            "'advanced_uaa' enables the experimental UAA path for uneven sequence/head shapes.",
        )
        omni_config_group.add_argument(
            "--ulysses-a2a-backend",
            type=str,
            default=None,
            # Kept in sync with vllm_omni.diffusion.data.ULYSSES_A2A_BACKENDS (asserted in tests); importing it here
            # would pull in vllm when the docs build renders the parser.
            choices=["auto", "nccl", "copy_engine"],
            help=(
                "Transport for the strict Ulysses all-to-all. 'auto' (default) uses the copy engine when the "
                "Ulysses group is on one node with CUDA peer access between all GPUs, otherwise 'nccl'. "
                "'copy_engine' uses CUDA copy engines on CUDA and TorchNPU on NPU. Only strict Ulysses layouts are "
                "eligible. NPU currently requires --enforce-eager, pure Ulysses over all ranks in one HCCS domain, "
                "TorchNPU NPUSHMEM and Triton-Ascend, with libshmem.so on LD_LIBRARY_PATH."
            ),
        )
        omni_config_group.add_argument(
            "--ulysses-overlap-chunks",
            type=int,
            default=None,
            help=(
                "Split each rank's attention heads into this many chunks and overlap their exchange with attention. "
                "Equal chunks require the count to divide num_heads / ulysses_degree. On Ascend, set "
                "ulysses_overlap_chunk_sizes in --additional-config to specify a positive head count for each chunk. "
                "Layers whose local head count differs from the sum of the chunk sizes use the standard exchange. "
                "NPU uses chunked HCCL over the default transport. CUDA requires the copy-engine transport and "
                "ignores this option when auto resolves to nccl. Requires strict pure Ulysses. 0 disables (default)."
            ),
        )
        omni_config_group.add_argument(
            "--ring",
            "--ring-degree",
            dest="ring_degree",
            type=int,
            default=None,
            help="Ring Sequence Parallelism degree for diffusion models. "
            "Equivalent to setting DiffusionParallelConfig.ring_degree.",
        )
        omni_config_group.add_argument(
            "--allgather-degree",
            dest="allgather_degree",
            type=int,
            default=None,
            help="AllGather-KV Sequence Parallelism degree for non-causal diffusion attention. "
            "Equivalent to setting DiffusionParallelConfig.allgather_degree.",
        )
        omni_config_group.add_argument(
            "--diffusion-quantization-config",
            type=json.loads,
            default=None,
            help=(
                "JSON string for diffusion quantization_config. "
                'Example: \'{"method":"fp8","activation_scheme":"dynamic"}\'.'
            ),
        )
        omni_config_group.add_argument(
            "--force-cutlass-fp8",
            action="store_true",
            default=None,
            help=(
                "Diffusion-only runtime override for ModelOpt FP8 checkpoints: "
                "force CUTLASS FP8 linear kernels on CUDA SM89+ devices. "
                "Ignored for BF16, non-ModelOpt FP8, ROCm, and older CUDA GPUs."
            ),
        )
        omni_config_group.add_argument(
            "--diffusion-flashinfer-autotune",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Diffusion-only: autotune FlashInfer GEMMs (on SM100+: MXFP8 and per-tensor FP8 linears) so they use "
                "tuned tactics instead of heuristics. Default: on for CUDA SM100+ with FlashInfer, off elsewhere; "
                "--no-diffusion-flashinfer-autotune disables it. The first request of each new shape pays the tuning; "
                "tactics are cached per rank under VLLM_CACHE_ROOT and reused after a restart."
            ),
        )

        # HSDP (Hybrid Sharded Data Parallel) parameters
        omni_config_group.add_argument(
            "--use-hsdp",
            dest="use_hsdp",
            action="store_true",
            help="Enable HSDP (Hybrid Sharded Data Parallel) for diffusion models. "
            "Shards model weights across GPUs to reduce per-GPU memory usage.",
        )
        omni_config_group.add_argument(
            "--hsdp-shard-size",
            type=int,
            default=-1,
            help="Number of GPUs to shard weights across. -1 = auto (world_size / replicate_size).",
        )
        omni_config_group.add_argument(
            "--hsdp-shard-layers",
            type=int,
            default=-1,
            help=("Shard only the first N DiT blocks under HSDP and keep the rest resident. -1 = shard every block."),
        )
        omni_config_group.add_argument(
            "--hsdp-data-parallel",
            action="store_true",
            help=(
                "Process one independent compatible request per HSDP rank while "
                "retaining collective parameter sharding. Requires all other "
                "parallel sizes to be 1."
            ),
        )
        omni_config_group.add_argument(
            "--hsdp-replicate-size",
            type=int,
            default=1,
            help="Number of replica groups for HSDP. Each group holds a full sharded copy.",
        )

        # Attention backend configuration
        omni_config_group.add_argument(
            "--diffusion-attention-backend",
            dest="diffusion_attention_backend",
            type=str,
            default=None,
            help="Diffusion attention backend (shorthand). "
            "Sets the default backend for all diffusion attention roles, e.g. 'FLASH_ATTN'. "
            "May be combined with --diffusion-attention-config.per_role.* overrides, "
            "but mutually exclusive with --diffusion-attention-config.default.backend.",
        )
        omni_config_group.add_argument(
            "--fastvideo-vsa-topk",
            type=int,
            default=None,
            help="Number of key/value blocks selected per query block by FASTVIDEO_VSA.",
        )
        omni_config_group.add_argument(
            "--diffusion-attention-config",
            "-dac",
            dest="diffusion_attention_config",
            type=json.loads,
            default=None,
            help="Diffusion attention config. Accepts JSON or vLLM-style dotted flags. "
            "Examples: "
            "--diffusion-attention-config.default.backend FLASH_ATTN, "
            "--diffusion-attention-config.default.backend TRTLLM_ATTN "
            "--diffusion-attention-config.default.skip_softmax.target_sparsity 0.5, "
            "--diffusion-attention-config.per_role.cross.backend SAGE_ATTN, "
            '--diffusion-attention-config \'{"default": {"backend": "FLASH_ATTN"}, '
            '"per_role": {"cross": {"backend": "SAGE_ATTN"}}}\'.',
        )

        omni_config_group.add_argument(
            "--diffusion-attention-schedule",
            type=_json_object,
            default=None,
            help="Startup attention profiles with either default step ranges or sigma noise windows, as JSON "
            "or dotted flags. Each profile is an independent attention config. Step ranges use zero-based "
            "[start, end), with null end meaning the actual sequence end. Sigma windows use scheduler "
            "sigma in [0, 1] as [low, high); a high of 1 includes 1. Non-empty default and sigma lists "
            "are mutually exclusive. "
            'Example: \'{"profiles": {"dense": {"default": "TORCH_SDPA"}}, '
            '"default": [{"start": 3, "end": null, "profile": "dense"}]}\'. Sigma example: '
            '\'{"profiles": {"dense": {"default": "TORCH_SDPA"}}, '
            '"sigma": [{"low": 0.0, "high": 0.3, "profile": "dense"}]}\'.',
        )

        # Cache optimization parameters
        omni_config_group.add_argument(
            "--cache-backend",
            type=str,
            default="none",
            help=(
                "Cache backend for diffusion models, options: 'tea_cache', "
                "'cache_dit', 'mag_cache', 'sea_cache', 'step_cache'"
            ),
        )
        omni_config_group.add_argument(
            "--cache-config",
            type=str,
            default=None,
            help="JSON string of cache configuration. "
            "TeaCache: '{\"rel_l1_thresh\": 0.2}'. "
            'MagCache: \'{"mag_threshold": 0.24, "mag_max_skip_steps": 5, "mag_retention_ratio": 0.1}\'. '
            "Calibration mode: add '\"mag_calibrate\": true'",
        )
        omni_config_group.add_argument(
            "--video-output-transport",
            type=_json_object,
            default=None,
            help=(
                "JSON object configuring video output transport: enable_device_postprocess enables GPU preparation; "
                "enable_registered_shm enables experimental CUDA-registered SHM for supported video outputs. "
                "enable_borrowed_frames enables borrowed RGB frames in MP4 response encoding. "
                "All default to false."
            ),
        )
        omni_config_group.add_argument(
            "--enable-cache-dit-summary",
            action="store_true",
            help="Enable cache-dit summary logging after diffusion forward passes.",
        )
        omni_config_group.add_argument(
            "--enable-execution-summary",
            action="store_true",
            help="Log one [OmniExecution] JSON line per finished request with what it ran and the runtime.",
        )
        omni_config_group.add_argument(
            "--step-execution",
            action="store_true",
            help="Enable per-step diffusion execution so running requests can be aborted between denoise steps.",
        )
        omni_config_group.add_argument(
            "--request-batch-max-wait-ms",
            type=_nonneg_finite_float,
            default=None,
            help="Request-mode batch admission: max milliseconds to wait for compatible "
            "requests to accumulate before scheduling a fused forward wave. "
            "0 disables admission. Defaults to 500 with --hsdp-data-parallel, else 0.",
        )
        # Server-level MixFusion defaults. Unset flags leave the deploy YAML's
        # per-stage ``enable_mixfusion`` / ``mixfusion_min_chunk_tokens`` /
        # ``mixfusion_max_chunks`` values in force; per-request extra_args still
        # take precedence over this server default.
        omni_config_group.add_argument(
            "--enable-mixfusion",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Enable mixed-resolution batch packing (MixFusion) in the diffusion scheduler "
                "as the server-level default (default: disabled). MixFusion requires step "
                "execution, which is enabled automatically when this flag is set. "
                "--no-enable-mixfusion overrides a deploy YAML stage enabled with enable_mixfusion."
            ),
        )
        omni_config_group.add_argument(
            "--mixfusion-min-chunk-tokens",
            type=int,
            default=None,
            help=(
                "MixFusion packing: minimum token budget per ragged-latent chunk (default: 256). "
                "Unset leaves the deploy YAML value in force."
            ),
        )
        omni_config_group.add_argument(
            "--mixfusion-max-chunks",
            type=int,
            default=None,
            help=(
                "MixFusion packing: maximum number of chunks packed into one fused forward "
                "(default: 128). Unset leaves the deploy YAML value in force."
            ),
        )

        # VAE memory optimization parameters
        omni_config_group.add_argument(
            "--vae-use-slicing",
            action="store_true",
            help="Enable VAE slicing for memory optimization (useful for mitigating OOM issues).",
        )
        omni_config_group.add_argument(
            "--vae-use-tiling",
            action="store_true",
            help="Enable VAE tiling for memory optimization (useful for mitigating OOM issues).",
        )
        omni_config_group.add_argument(
            "--vae-tile-auto-batch",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Automatically batch compatible VAE image tiles within the memory budget. "
                "Requires --vae-use-tiling. Tiling alone keeps native execution."
            ),
        )
        omni_config_group.add_argument(
            "--vae-tile-graph",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Request graph replay for VAE tiles. Requires --vae-use-tiling. "
                "Replay one tile at a time unless --vae-tile-auto-batch is also enabled."
            ),
        )
        omni_config_group.add_argument(
            "--vae-stack-tiles",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Decode a rank's VAE spatial tiles in batches of up to 7 (default). Currently only the "
                "MiniMax-H3 video VAE reads this flag; other models ignore it. --no-vae-stack-tiles "
                "decodes one tile at a time."
            ),
        )
        omni_config_group.add_argument(
            "--vae-fast-path",
            choices=("off", "lossless", "channels_last"),
            default="lossless",
            help=(
                "Wan VAE decoder fast path. 'lossless' (default) installs bit-exact fused kernels; "
                "'channels_last' additionally switches decoder convolutions to channels-last memory "
                "format and fuses RMSNorm+SiLU (faster, not bit-exact); 'off' keeps the reference "
                "diffusers implementation."
            ),
        )

        omni_config_group.add_argument(
            "--vae-encode-fast-path",
            choices=("off", "lossless", "channels_last"),
            default="lossless",
            help=(
                "Cosmos3/Wan2.2 residual VAE encoder fast path, independent of --vae-fast-path. "
                "'lossless' (default) preserves reference values; 'channels_last' also switches "
                "encoder convolution layouts and fuses reductions (not bit-exact); 'off' uses "
                "the reference encoder."
            ),
        )

        omni_config_group.add_argument(
            "--vae-spatial-temporal-chunk-size",
            type=int,
            default=None,
            help="Latent frames per Wan spatial-shard VAE decode chunk after the first frame. "
            "Default: min(4, SP GPU count) for channels_last; 1 for off or lossless. "
            "Larger chunks use more memory and may change rounding; use 1 for the original chunking. "
            "Does not affect single-GPU or tile decode.",
        )

        # Parallel weight loading (faster diffusion startup)
        omni_config_group.add_argument(
            "--disable-multithread-weight-load",
            action="store_false",
            dest="enable_multithread_weight_load",
            default=True,
            help="Disable multi-threaded safetensors loading (default: enabled with 4 threads).",
        )
        omni_config_group.add_argument(
            "--enable-broadcast-weight-load",
            action="store_true",
            dest="enable_broadcast_weight_load",
            default=False,
            help="Enable Rank-0 shared weight broadcast across workers for HSDP (default: disabled).",
        )
        omni_config_group.add_argument(
            "--num-weight-load-threads",
            type=int,
            default=4,
            help="Number of threads for parallel weight loading (default: 4).",
        )

        omni_config_group.add_argument(
            "--weight-backend",
            "--weight_backend",
            choices=["legacy"],
            default=None,
            help="Diffusion weight implementation (default: legacy).",
        )

        # diffusion model offload parameters
        omni_config_group.add_argument(
            "--diffusion-offload-config",
            type=json.loads,
            default=None,
            help="Diffusion CPU-offload config as JSON. "
            "Set mode to module or layer, list dit and/or text_encoder in "
            "components, and put layer-only tuning under layer_options. "
            "Layer settings are weight_transfer (rank-local or allgather) and "
            "resident_layers (DiT only).",
        )
        omni_config_group.add_argument(
            "--kv-isolate",
            action="store_true",
            default=None,
            help="Experimental MiniMax-H3 visual-reference isolation with one-time KV capture, "
            "Host INT8 and asynchronous layer prefetch. Changes model semantics and takes "
            "precedence over --kv-offload-config.",
        )
        omni_config_group.add_argument(
            "--kv-offload-config",
            type=json.loads,
            default=None,
            help="MiniMax-H3 reference-KV cache as JSON: mode=on, "
            "kv_refresh_interval (default 2), kv_host_quantization=none|fp8|int8. "
            "kv_packet_io enables A5 Ulysses packet reuse. kv_packet_resident keeps "
            "unquantized packets on device. Both default to false. "
            "Reference projections are skipped on reuse steps. "
            "Omit to keep the existing attention path.",
        )
        omni_config_group.add_argument(
            "--enable-cpu-offload",
            action="store_true",
            help="Compatibility alias for model-level CPU offload. New integrations should use "
            "--diffusion-offload-config with mode=module and explicit components.",
        )
        omni_config_group.add_argument(
            "--enable-layerwise-offload",
            action="store_true",
            help="Compatibility alias for layerwise CPU offload. New integrations should use "
            "--diffusion-offload-config with mode=layer and explicit components.",
        )
        omni_config_group.add_argument(
            "--enable-distributed-layerwise-offload",
            action="store_true",
            help="Compatibility alias for distributed layerwise CPU offload. "
            "New integrations should use mode=layer and configure weight transfer per component.",
        )
        omni_config_group.add_argument(
            "--enable-submodule-offload",
            action="store_true",
            help="Enable sub-module level weight offload for DiT blocks. "
            "Streams attn/mlp/adaln weights independently within each block, "
            "overlapping H2D transfer with sub-module compute. "
            "Uses finer-grained weight staging than block-level DLO. "
            "Reuses DLO infrastructure (AllGather, mmap, pin_memory, copy/comm streams). "
            "Token Refiner blocks keep DLO block-level hooks.",
        )
        omni_config_group.add_argument(
            "--dlo-use-allgather",
            dest="dlo_use_allgather",
            action="store_true",
            default=True,
            help="Compatibility option; use component weight_transfer=allgather in new configurations. "
            "Use shard + AllGather for weight reconstruction (default: True). "
            "When disabled (--dlo-no-use-allgather), each rank streams the "
            "standard loader's rank-local tensors via H2D only — no additional "
            "DP sharding, no AllGather, and no concurrent-request requirement.",
        )
        omni_config_group.add_argument(
            "--dlo-no-use-allgather",
            dest="dlo_use_allgather",
            action="store_false",
            help=(
                "Compatibility option; use component weight_transfer=rank-local in new configurations. "
                "Disable AllGather and stream standard-loader rank-local weights "
                "independently (including existing TP shards)."
            ),
        )
        omni_config_group.add_argument(
            "--dlo-resident-layers",
            type=int,
            default=0,
            help="Compatibility option; use layer_options.dit.resident_layers in new configurations.",
        )
        omni_config_group.add_argument(
            "--dlo-chunk-size-mb",
            type=int,
            default=64,
            help="Full-chunk target size in MiB for distributed layerwise offload "
            "(each chunk is one host-to-device copy + AllGather unit).",
        )
        omni_config_group.add_argument(
            "--mh-moe-num-head-groups",
            type=int,
            default=0,
            help="Divide all MoE heads into N groups. Each group holds H/N heads and "
            "W/N cards; cards within a group allgather the group's expert weights "
            "per layer (overlapped with attention), while cards across groups exchange "
            "tokens via all-to-all. 0 = disabled (native head-EP path). "
            "When N equals the world size the layout degenerates to the native path "
            "and the feature falls back silently.",
        )
        omni_config_group.add_argument(
            "--mh-moe-prefetch-overlap-layers",
            type=int,
            default=0,
            help="Layers of compute used to hide one MoE weight gather while "
            "--mh-moe-num-head-groups is active: 0 = this layer's attention (the gather is issued "
            "at the layer's own start); 1 = the whole preceding block (issued one block ahead). "
            "Other values are rejected.",
        )
        omni_config_group.add_argument(
            "--host-weight-runtime-mode",
            choices=("disabled", "preferred", "required"),
            default="disabled",
            help=(
                "Host Weight Runtime policy for eligible no-AllGather DLO: "
                "disabled does not consult HWR; preferred restores an exact hit "
                "or canonically loads and publishes on a miss; required restores "
                "an exact hit or fails startup. Populate a required store with "
                "preferred first."
            ),
        )
        omni_config_group.add_argument(
            "--host-weight-runtime-root",
            type=str,
            default=None,
            help=(
                "Writable node-local Host Weight Runtime store shared by workers "
                "in one storage domain. Required for preferred and required; use "
                "the same persistent path for population and serving."
            ),
        )
        omni_config_group.add_argument(
            "--dlo-host-registration-limit-gib",
            type=float,
            default=0.0,
            help=(
                "Optional per-worker GiB ceiling for registering an HWR mmap for direct H2D. "
                "Zero applies no additional ceiling. Eligible no-AllGather HWR hits attempt registration "
                "under the existing pinned-memory policy and fall back to bounded staging when unavailable."
            ),
        )
        # Video model parameters (e.g., Wan2.2) - engine-level
        omni_config_group.add_argument(
            "--boundary-ratio",
            type=float,
            default=None,
            help="Boundary split ratio for low/high DiT in video models (e.g., 0.875 for Wan2.2).",
        )
        omni_config_group.add_argument(
            "--flow-shift",
            type=float,
            default=None,
            help="Scheduler flow_shift for video models (e.g., 5.0 for 720p, 12.0 for 480p).",
        )
        # Diffusion KV-cache quantization uses dedicated flags so we do not reuse
        # vLLM's --kv-cache-dtype (AR cache dtype, default "auto").
        omni_config_group.add_argument(
            "--diffusion-kv-cache-dtype",
            type=str,
            default=None,
            help="Diffusion Q/K/V precision: fp8, mxfp8, mxfp4, or float (NPU). "
            "Separate from vLLM --kv-cache-dtype. Use --diffusion-attention-config for per-role fallback.",
        )
        omni_config_group.add_argument(
            "--diffusion-kv-cache-skip-steps",
            type=str,
            default=None,
            help="Diffusion KV-cache quantization skip-step selector, e.g. '0-9,20,25-30'.",
        )
        omni_config_group.add_argument(
            "--diffusion-kv-cache-skip-layers",
            type=str,
            default=None,
            help="Diffusion KV-cache quantization skip-layer selector, e.g. '0,1,4-8'.",
        )
        omni_config_group.add_argument(
            "--cfg-parallel-size",
            type=int,
            default=1,
            help="Number of devices used to execute diffusion guidance passes in parallel. "
            "Equivalent to setting DiffusionParallelConfig.cfg_parallel_size.",
        )
        omni_config_group.add_argument(
            "--vae-patch-parallel-size",
            type=int,
            default=1,
            help="VAE parallelism degree for diffusion models. "
            "Distributes VAE decode across ranks using --vae-parallel-mode. "
            "Equivalent to setting DiffusionParallelConfig.vae_patch_parallel_size.",
        )
        omni_config_group.add_argument(
            "--text-encoder-tp-size",
            type=int,
            default=None,
            help="Tensor-parallel degree for the diffusion text encoder. "
            "Shards the encoder across the first N DiT ranks. "
            "Equivalent to setting DiffusionParallelConfig.text_encoder_tp_size.",
        )
        omni_config_group.add_argument(
            "--vae-parallel-mode",
            type=str,
            default="tile",
            choices=["tile", "batch", "spatial_shard_height", "spatial_shard_width"],
            help="VAE parallel decode strategy for diffusion models. "
            "'tile' (default) uses patch/tile parallel decode; "
            "'batch' distributes complete images for AutoencoderKL/Flux2 with DP/PP/CFG sizes of 1; "
            "'spatial_shard_height'/'spatial_shard_width' use spatially-sharded decode that splits "
            "decoder feature maps along height/width and exchanges halo regions. "
            "Wan requires vae_patch_parallel_size to match the DiT group size; a mismatch uses "
            "its tile-parallel fallback for non-streaming decode above the tile threshold. "
            "Qwen-Image VAEs (including Ming-Image) require the size to match the VAE executor "
            "process-group size and raise ValueError on mismatch, without tile fallback. "
            "Equivalent to setting DiffusionParallelConfig.vae_parallel_mode.",
        )

        # Default sampling parameters
        omni_config_group.add_argument(
            "--default-sampling-params",
            type=str,
            help="Json str for Default sampling parameters, \n"
            'Structure: {"<stage_id>": {<sampling_param>: value, ...}, ...}\n'
            'e.g., \'{"0": {"num_inference_steps":50, "guidance_scale":1}}\'. '
            "Currently only supports diffusion models.",
        )
        # Diffusion model mixed precision
        omni_config_group.add_argument(
            "--max-generated-image-size",
            default=7680 * 4320,  # 8K resolution
            type=int,
            help="Maximum generated image size in pixels (height * width).",
        )
        # Diffusion model (mainly video generation models) streaming output mode
        omni_config_group.add_argument(
            "--diffusion-streaming-output",
            dest="diffusion_streaming_output",
            action="store_true",
            default=False,
            help="Enable chunked streaming output for diffusion (mainly video generation) models that support it.",
        )
        # TTS-specific parameters
        omni_config_group.add_argument(
            "--tts-max-instructions-length",
            type=int,
            default=None,
            help="Maximum length for TTS voice style instructions (overrides the pipeline default, default: 500).",
        )

        # Disable safety guardrails for this server (currently only applicable for Cosmos3 and PAN2)
        # TODO: drop once --model-config-override lands (3/N config refactor)
        omni_config_group.add_argument(
            "--no-guardrails",
            dest="no_guardrails",
            action="store_true",
            help="Disable Cosmos3 and PAN2 text/video safety guardrails for this server.",
        )
        omni_config_group.add_argument(
            "--robot-openpi-idle-timeout",
            type=_nonneg_finite_float,
            default=30.0,
            help=(
                "Seconds the /v1/realtime/robot/openpi endpoint waits for the next request "
                "before closing an idle WebSocket (default: 30). Set to 0 to disable the timeout."
            ),
        )

        # Enable diffusion pipeline profiling
        omni_config_group.add_argument(
            "--enable-diffusion-pipeline-profiler",
            action="store_true",
            help="Enable diffusion pipeline profiler to display stage durations.",
        )
        omni_config_group.add_argument(
            "--enable-ar-profiler",
            action="store_true",
            help="Enable AR stage profiler to include AR stage timing in stage_durations.",
        )
        omni_config_group.add_argument(
            "--enable-orch-monitor",
            action="store_true",
            help="Enable orchestrator window monitor and write a JSON log at shutdown.",
        )

        # Stash via type(self) so the docs hook (which execs this function in a
        # sandboxed globals dict via ``DummySelf``) doesn't fail on a NameError.
        type(self)._parser = serve_parser

        self._parser = serve_parser
        return serve_parser


def _build_multi_api_stage_runtime(args: TrackingNamespace, num_api_servers: int) -> StageRuntime:
    """Resolve the local EngineCore stages that the parent process owns."""
    from vllm_omni.config.resolver import resolve_omni_config
    from vllm_omni.engine.stage_runtime import StageRuntime

    kwargs = args.get_explicit_kwargs_dict()
    model = kwargs.pop("model", None) or args.model

    trust_remote_code = kwargs.get("trust_remote_code")
    if trust_remote_code is False:
        trust_remote_code = None
    config_inputs = prepare_stage_config_inputs(
        model,
        kwargs,
        trust_remote_code=trust_remote_code,
        snapshot_model=True,
    )
    model = config_inputs.model
    kwargs = config_inputs.kwargs
    resolved = resolve_omni_config(
        model,
        cli_overrides=kwargs,
        trust_remote_code=config_inputs.trust_remote_code,
        deploy_config_path=config_inputs.deploy_config_path,
        stage_overrides=config_inputs.stage_overrides,
        strategy_config_path=config_inputs.strategy_config_path,
    )

    config_path = resolved.config_path
    stage_configs = list(resolved.stage_configs)

    if resolved.weight_sharing is not None:
        raise ValueError("weight sharing requires one API server with local stage ownership")

    sleep_stages = [
        int(getattr(stage_config, "stage_id", stage_index))
        for stage_index, stage_config in enumerate(stage_configs)
        if bool(
            getattr(
                getattr(stage_config, "model_config", getattr(stage_config, "engine_args", None)),
                "enable_sleep_mode",
                False,
            )
        )
    ]
    if sleep_stages:
        raise ValueError(
            "--api-server-count > 1 cannot be combined with sleep mode; "
            f"disable enable_sleep_mode for stage(s) {sleep_stages}"
        )

    async_chunk = any(
        bool(
            getattr(
                getattr(stage, "connector_config", None),
                "async_chunk",
                getattr(getattr(stage, "engine_args", None), "async_chunk", False),
            )
        )
        for stage in stage_configs
    )
    return StageRuntime(
        stage_configs=stage_configs,
        model=model,
        config_path=config_path,
        stage_init_timeout=int(getattr(args, "stage_init_timeout", 300)),
        parallel_stage_init=bool(getattr(args, "parallel_stage_init", False)),
        async_chunk=async_chunk,
        tokenizer=getattr(args, "tokenizer", None),
        log_stats=not bool(getattr(args, "disable_log_stats", False)),
    )


def _wait_for_multi_api_server_completion(
    api_server_manager: APIServerProcessManager,
    engine_launch: StageEngineLaunch,
) -> None:
    """Wait until API workers complete or any shared stage engine fails."""
    from multiprocessing import connection

    api_processes = list(api_server_manager.processes)
    engine_processes = [
        process
        for resources in engine_launch.resources
        if resources.manager is not None
        for process in resources.manager.processes
    ]
    api_by_sentinel = {process.sentinel: process for process in api_processes}
    engine_by_sentinel = {process.sentinel: process for process in engine_processes}

    while api_by_sentinel:
        ready = connection.wait([*api_by_sentinel, *engine_by_sentinel])
        for sentinel in ready:
            if sentinel in engine_by_sentinel:
                process = engine_by_sentinel[sentinel]
                raise RuntimeError(
                    f"Shared stage engine process {process.name} (PID: {process.pid}) "
                    f"exited with code {process.exitcode}"
                )
            process = api_by_sentinel.pop(sentinel)
            if process.exitcode != 0:
                raise RuntimeError(
                    f"API server process {process.name} (PID: {process.pid}) exited with code {process.exitcode}"
                )


class _EngineAddressListener:
    """Present an engine-bound ZMQ address as vLLM's ``ZmqListener`` interface.

    Omni stage engines bind their own ZMQ sockets (stable IPC paths), so the
    API-server manager receives the already-bound address instead of a
    frontend-owned listener socket; workers connect by address exactly as
    before upstream f226af0e11 switched ``APIServerProcessManager`` to
    inherited listeners.
    """

    def __init__(self, address: str) -> None:
        self.address = address

    @property
    def socket(self) -> None:
        return None

    def close(self) -> None:
        pass

    def cleanup(self) -> None:
        pass


def _start_api_server_process_manager(**manager_kwargs: object) -> APIServerProcessManager:
    """Construct vLLM's API server process manager.

    Since upstream f226af0e11 the manager owns its own rollback: when a worker
    ``Process.start`` fails inside ``__init__``, it shuts down the previously
    started processes and cleans up every ZMQ listener itself.
    """
    from vllm.v1.utils import APIServerProcessManager

    return APIServerProcessManager(**manager_kwargs)


def run_multi_api_server_omni(args: TrackingNamespace) -> None:
    """Launch API subprocesses that share one set of local stage engines."""
    from vllm.entrypoints.launchers.launcher import setup_server
    from vllm.v1.metrics.prometheus import setup_multiprocess_prometheus

    num_api_servers = int(args.api_server_count)
    if num_api_servers < 2:
        raise ValueError(f"api_server_count must be >= 2, got {num_api_servers}")

    setup_multiprocess_prometheus()
    shutdown_requested = False

    def signal_handler(signum: int, frame: FrameType | None) -> None:
        nonlocal shutdown_requested
        logger.debug("Received %d signal.", signum)
        if not shutdown_requested:
            shutdown_requested = True
            raise SystemExit

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    listen_address, sock = setup_server(args, reuse_port=True)
    # API processes share one server-scoped scratch directory.
    shared_dir = create_api_server_shared_dir()
    args._omni_api_server_shared_dir = shared_dir
    stage_runtime = None
    api_server_manager = None
    engine_launch = None
    try:
        stage_runtime = _build_multi_api_stage_runtime(args, num_api_servers)
        with stage_runtime.launch_stage_engines(num_api_servers) as engine_launch:
            args._omni_stage_client_configs = engine_launch.client_configs
            primary_addresses = engine_launch.resources[0].addresses
            if primary_addresses is None:
                raise RuntimeError("Primary stage engine returned no addresses")
            timeout = float(getattr(args, "shutdown_timeout", 5) or 5)
            api_server_manager = _start_api_server_process_manager(
                listen_address=listen_address,
                sock=sock,
                args=args,
                num_servers=num_api_servers,
                input_listeners=[_EngineAddressListener(addr) for addr in primary_addresses.inputs],
                output_listeners=[_EngineAddressListener(addr) for addr in primary_addresses.outputs],
                target_server_fn=run_omni_api_server_worker_proc,
            )
            engine_launch.watched_frontend_processes.extend(api_server_manager.processes)

        _wait_for_multi_api_server_completion(api_server_manager, engine_launch)
    finally:
        timeout = float(getattr(args, "shutdown_timeout", 5) or 5)
        try:
            if api_server_manager is not None:
                api_server_manager.shutdown(timeout=timeout)
            if engine_launch is not None:
                engine_launch.shutdown()
            if stage_runtime is not None:
                stage_runtime.shutdown()
        finally:
            sock.close()
            remove_api_server_shared_dir(shared_dir)
        if shutdown_requested:
            logger.info("Shared API server shutdown completed")


def run_headless(args: TrackingNamespace) -> None:
    """Run a single stage in headless mode.

    Honors ``--omni-dp-size-local``: launches that many replicas locally for
    ``--stage-id``. Each replica registers with the head's OmniMasterServer
    (auto-assigned replica id when ``--omni-dp-size-local > 1`` so multiple
    headless invocations can coexist) and reports heartbeats to the head's
    OmniCoordinator.
    """
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.version import __version__ as VLLM_VERSION

    from vllm_omni.config.resolver import resolve_omni_config
    from vllm_omni.distributed.omni_connectors.utils.config import get_stage_connector_role, stage_sends_async_output
    from vllm_omni.distributed.omni_connectors.utils.initialization import resolve_omni_kv_config_for_stage
    from vllm_omni.engine.stage_engine_startup import (
        get_headless_replica_devices,
        get_headless_runtime_config,
        launch_headless_diffusion_replicas,
        launch_headless_llm_replicas,
    )
    from vllm_omni.engine.stage_init_utils import (
        build_engine_args_dict,
        build_engine_args_dict_from_omni_stage_config,
        build_vllm_config,
        get_stage_connector_spec,
        inject_omni_kv_connector_config,
        load_omni_transfer_config_for_model,
        prepare_engine_environment,
        stage_runtime_env,
    )

    model = args.model
    stage_id: int | None = args.stage_id
    omni_master_address: str | None = args.omni_master_address
    omni_master_port: int | None = args.omni_master_port
    worker_backend: str | None = args.worker_backend
    omni_replica_address: str | None = getattr(args, "omni_replica_address", None)
    omni_dp_size_local: int = max(1, int(getattr(args, "omni_dp_size_local", 1) or 1))

    if not model:
        raise ValueError("Failed to pass model from kwargs")
    if stage_id is None:
        raise ValueError("--stage-id is required in headless mode")
    if omni_master_address is None or omni_master_port is None:
        raise ValueError("--omni-master-address and --omni-master-port are required in headless mode")
    if worker_backend != "multi_process":
        raise ValueError("headless mode requires worker_backend=multi_process")

    if bool(getattr(args, "parallel_stage_init", False)):
        logger.warning(
            "parallel_stage_init has no effect in single-stage mode (--stage-id, --headless): "
            "this process launches one stage, which initializes under the serial device lock."
        )

    # Filter down to a dict of things explicitly requested by the user
    args_dict = args.get_explicit_kwargs_dict()
    args_dict.pop("parallel_stage_init", None)

    # ``--replica-id`` is deprecated and ignored — replica ids are
    # auto-assigned by ``OmniMasterServer`` so headless processes carry
    # no knowledge of their per-replica id at launch time. Warn (don't
    # error) when the operator still supplies it so existing launchers
    # keep working with a single log line.
    if "replica_id" in args_dict:
        logger.warning(
            "[Headless] --replica-id is deprecated and ignored "
            "(supplied value: %s). Replica ids are auto-assigned by the "
            "master server.",
            args.replica_id,
        )
        args_dict.pop("replica_id")

    config_inputs = prepare_stage_config_inputs(
        model,
        args_dict,
        # store_true cannot express an explicit False: absent maps to None
        # ("not specified") so the deploy yaml's per-stage value applies.
        trust_remote_code=getattr(args, "trust_remote_code", None) or None,
    )
    args_dict = config_inputs.kwargs
    resolved = resolve_omni_config(
        model,
        trust_remote_code=config_inputs.trust_remote_code,
        cli_overrides=args_dict,
        deploy_config_path=config_inputs.deploy_config_path,
        stage_overrides=config_inputs.stage_overrides,
        strategy_config_path=config_inputs.strategy_config_path,
    )
    config_path = resolved.config_path
    stage_configs = list(resolved.stage_configs)

    if resolved.weight_sharing is not None:
        raise ValueError("weight sharing does not support headless stages; launch both stages in one local server")

    try:
        stage_cfg = resolved.stage_by_id(stage_id)
    except KeyError:
        raise ValueError(
            f"No stage config found for stage_id={stage_id}. Available stage ids: {[c.stage_id for c in stage_configs]}"
        ) from None

    prepare_engine_environment()
    per_replica_devices = get_headless_replica_devices(stage_cfg, stage_id, omni_dp_size_local)

    if stage_cfg.stage_type == "diffusion":
        launch_headless_diffusion_replicas(
            model=model,
            stage_cfg=stage_cfg,
            stage_configs=stage_configs,
            stage_id=stage_id,
            omni_master_address=omni_master_address,
            omni_master_port=omni_master_port,
            omni_dp_size_local=omni_dp_size_local,
            per_replica_devices=per_replica_devices,
            config_path=cast(str, config_path),
            replica_bind_address=omni_replica_address,
            stage_init_timeout=args.stage_init_timeout,
        )
        return

    from vllm_omni.engine.stage_engine_startup import fetch_deployment_id

    expected_deployment_id = fetch_deployment_id(
        omni_master_address=omni_master_address,
        omni_master_port=omni_master_port,
        stage_init_timeout=args.stage_init_timeout,
    )
    omni_transfer_config = load_omni_transfer_config_for_model(
        model,
        config_path,
        deployment_scope=expected_deployment_id,
    )
    omni_kv_connector = resolve_omni_kv_config_for_stage(omni_transfer_config, stage_id)
    stage_connector_spec = get_stage_connector_spec(
        omni_transfer_config=omni_transfer_config,
        stage_id=stage_id,
        stage_config=stage_cfg,
        async_chunk=bool(
            getattr(getattr(stage_cfg, "connector_config", None), "async_chunk", None)
            if hasattr(stage_cfg, "connector_config")
            else stage_cfg.engine_args.get("async_chunk", False)
        ),
    )

    engine_args_dict = (
        build_engine_args_dict_from_omni_stage_config(
            stage_cfg, model, stage_connector_spec=stage_connector_spec, cli_tokenizer=getattr(args, "tokenizer", None)
        )
        if hasattr(stage_cfg, "connector_config")
        else build_engine_args_dict(
            stage_cfg, model, stage_connector_spec=stage_connector_spec, cli_tokenizer=getattr(args, "tokenizer", None)
        )
    )

    inject_omni_kv_connector_config(engine_args_dict, omni_kv_connector, stage_id)

    vllm_config, executor_class = build_vllm_config(
        stage_cfg,
        model,
        stage_connector_spec=stage_connector_spec,
        engine_args_dict=engine_args_dict,
        headless=True,
        watermark_config=args.watermark_config,
        local_replica_count=omni_dp_size_local,
    )
    parallel_config = vllm_config.parallel_config

    shutdown_requested = False

    def signal_handler(signum: int, frame: FrameType | None) -> None:
        nonlocal shutdown_requested
        logger.debug("Received %d signal.", signum)
        if not shutdown_requested:
            shutdown_requested = True
            raise SystemExit

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    if parallel_config.node_rank_within_dp > 0:
        head_node_address = f"{parallel_config.master_addr}:{parallel_config.master_port}"
        logger.info(
            "Launching vLLM-Omni (v%s) headless multiproc executor, "
            "with head node address %s for torch.distributed process group.",
            VLLM_VERSION,
            head_node_address,
        )

        with stage_runtime_env(stage_id, get_headless_runtime_config(stage_cfg)):
            executor = MultiprocExecutor(vllm_config, monitor_workers=False)
        executor.start_worker_monitor(inline=True)
        return

    model_config = vllm_config.model_config
    middle_stage = (
        getattr(model_config, "async_chunk", False)
        and not getattr(model_config, "final_output", False)
        and get_stage_connector_role(model_config) == "receiver"
        and stage_sends_async_output(model_config)
    )

    launch_headless_llm_replicas(
        vllm_config=vllm_config,
        executor_class=executor_class,
        log_stats=not args.disable_log_stats and (args.log_stats or middle_stage),
        omni_master_address=omni_master_address,
        omni_master_port=omni_master_port,
        stage_id=stage_id,
        stage_config=stage_cfg,
        omni_dp_size_local=omni_dp_size_local,
        per_replica_devices=per_replica_devices,
        replica_bind_address=omni_replica_address,
        expected_deployment_id=expected_deployment_id,
    )


def cmd_init() -> list[CLISubcommand]:
    return [OmniServeCommand()]
