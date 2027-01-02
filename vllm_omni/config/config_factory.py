# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Config factories for vllm-omni, e.g., StageConfigFactory."""

from __future__ import annotations

import functools
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from transformers import PretrainedConfig
from vllm.logger import init_logger
from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.transformers_utils.runai_utils import ObjectStorageModel, is_runai_obj_uri

from vllm_omni.config.endpoint_policy import EndpointRestriction
from vllm_omni.config.omni_config import (
    VllmOmniConfig,
    VllmOmniDiffusionStageConfig,
    _orchestrator_cli_overrides,
    normalize_and_validate_diffusion_engine_ingress_kwargs,
)
from vllm_omni.config.pipeline_registry import DEPLOY_PIPELINE_ALIASES, OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import (
    _DEPLOY_DIR,
    DeployConfig,
    PipelineConfig,
    StageConfig,
    StageDeployConfig,
    StageExecutionType,
    StagePipelineConfig,
    StageType,
    _extract_platform_overrides,
    build_stage_runtime_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
    normalize_pipeline_cli_overrides,
)
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.io_support import get_diffusion_output_type
from vllm_omni.diffusion.utils.hf_utils import _looks_like_dreamzero
from vllm_omni.model_executor.models.qwen3_tts.prefill_grid import configure_talker_prefill_grid

logger = init_logger(__name__)


# Default degree for any parallel axis / replica count that isn't set anywhere
# (CLI, deploy YAML, or pipeline default): a single, un-parallelized rank.
# TODO(composable_parallel): this "1" default and the per-axis device-layout
# fallbacks are currently re-derived in the merge, apply, and reconcile layers.
# Centralize them in one schema so the pre-spawn device guard and the engine-args
# defaults can't drift apart. This is the light slice; the full device-layout
# centralization is tracked as a follow-up.
_DEFAULT_PARALLEL_DEGREE = 1


@dataclass(frozen=True)
class _LegacyConfigResolution:
    """Factory-owned result for the temporary legacy runtime bridge."""

    stage_configs: list[StageConfig]
    pipeline_config: PipelineConfig
    omni_lb_policy: str | None


@functools.cache
def _materialize_object_storage_configs(model: str) -> str:
    """Materialize an object-storage model URI's config files locally.

    vLLM's Run:AI streamer keeps ``s3://``/``gs://``/``az://`` URIs opaque until
    each stage builds its ``ModelConfig``; parent-process resolution (HF config
    lookup, pipeline/pipeline-key matching) would instead hand the URI to
    ``huggingface_hub`` helpers, which reject it with ``HFValidationError``.
    Pull the lightweight files once into vLLM's deterministic
    ``model_streamer/<hash>`` directory so config reads work here, and so the
    stage processes' own pull lands in that same directory.

    Returns the input unchanged for non object-storage paths.
    """
    if not is_runai_obj_uri(model):
        return model
    object_storage_model = ObjectStorageModel(url=model)
    object_storage_model.pull_files(model, allow_pattern=["*.model", "*.py", "*.json"])
    logger.info("Materialized object-storage configs for %s at %s", model, object_storage_model.dir)
    return object_storage_model.dir


def _name_match_candidate(model: str) -> str:
    """Last path component of a model reference, used for name-based matching.

    Object-storage URIs and HF repo ids carry non-model segments (bucket name,
    organization) that must not participate in substring matching; e.g. a
    bucket named ``qwen3-tts-models`` holding a ``Qwen3-Omni`` checkpoint must
    not resolve to the ``qwen3_tts`` pipeline.
    """
    return model.rstrip("/").rsplit("/", 1)[-1]


def _is_removed_chatterbox_turbo_name(model: str) -> bool:
    """True when the basename contains ``chatterbox-turbo`` or ``chatterbox_turbo`` as a token."""
    name = _name_match_candidate(model).lower()
    for marker in ("chatterbox-turbo", "chatterbox_turbo"):
        start = 0
        while (index := name.find(marker, start)) != -1:
            before = index == 0 or not name[index - 1].isalnum()
            end = index + len(marker)
            after = end == len(name) or not name[end].isalnum()
            if before and after:
                return True
            start = index + 1
    return False


def _match_pipeline_key(model: str, keys: Iterable[str]) -> str | None:
    model_lower = _name_match_candidate(model).lower().replace("-", "").replace("_", "")
    best: str | None = None
    best_len = 0
    for key in keys:
        candidate = key.lower().replace("-", "").replace("_", "")
        if candidate and candidate in model_lower and len(candidate) > best_len:
            best, best_len = key, len(candidate)
    return best


def with_trust_remote_code_override(
    overrides: Mapping[str, Any],
    trust_remote_code: bool | None,
) -> dict[str, Any]:
    """Merge the tri-state ``trust_remote_code`` into an override mapping.

    Single home for the precedence rule (explicit caller value > deploy
    yaml per-stage value > vLLM default False): a non-None value becomes an
    explicit override; ``None`` means "not specified" and leaves the deploy
    yaml's per-stage setting in effect. The serve ``--trust-remote-code``
    flag is store_true — its absent-False must be mapped to ``None`` at the
    CLI boundary before reaching here, since it cannot express an explicit
    False.
    """
    merged = dict(overrides)
    if trust_remote_code is not None:
        merged["trust_remote_code"] = trust_remote_code
    return merged


class StageConfigFactory:
    """Factory that loads pipeline YAML and merges CLI overrides.

    Production startup source selection is owned by
    :func:`vllm_omni.config.resolver.resolve_omni_config`. Factory methods are
    lower-level construction primitives for that resolver, config internals,
    and focused tests; entrypoints and engines must not call them directly.

    Handles both single-stage and multi-stage models.

    Pipelines are declared in ``vllm_omni/config/pipeline_registry.py`` and
    where keys in OMNI_PIPELINES map to either a PipelineConfig, or a callable
    which accepts a Transformers config as an arg & resolves to a PipelineConfig.

    NOTE: Models with generic HF ``model_type`` collisions (e.g. MiMo Audio
    reports ``qwen2``) should declare ``hf_architectures=(...)`` on their
    ``PipelineConfig`` so the factory can disambiguate via ``hf_config.architectures``.
    """

    @classmethod
    def get_pipeline_endpoint_restrictions(
        cls,
        model: str,
        trust_remote_code: bool,
        deploy_config_path: str | None,
    ) -> tuple[EndpointRestriction, ...]:
        """Given a model string, determine the corresponding endpoint restrictions.

        Args:
            model: Model name or path.
            trust_remote_code: Whether to trust remote code for HF config loading.
            deploy_config_path: Optional path to the deploy config for the pipeline.

        Returns:
            A tuple of model specific endpoint restrictions.
        """
        pipeline_cfg = StageConfigFactory.get_pipeline_config(
            model=model,
            trust_remote_code=trust_remote_code,
            deploy_config_path=deploy_config_path,
        )
        return pipeline_cfg.endpoint_restrictions if pipeline_cfg else ()

    @classmethod
    @functools.cache
    def get_hf_config(
        cls, model: str, trust_remote_code: bool, *, revision: str | None = None
    ) -> PretrainedConfig | None:
        """Fetch the HF config (if it exists) from the model directory.

        Args:
            model: Model name or path.
            trust_remote_code: Whether to trust remote code for HF config loading.
            revision: Model revision to use for config discovery.

        Returns:
            the model's config or None.
        """
        hf_config = None
        try:
            # Upstream `get_config` requires a bool; treat an unspecified (None) flag as False.
            return get_config(
                _materialize_object_storage_configs(model),
                trust_remote_code=bool(trust_remote_code),
                revision=revision,
            )
        except Exception as e:
            logger.debug(f"`get_config` failed with exception {e}; inferred HF config is None")
        return hf_config

    @classmethod
    @functools.cache
    def get_top_level_hf_config(
        cls, model: str, trust_remote_code: bool, *, revision: str | None = None
    ) -> PretrainedConfig | None:
        """Rebuild the checkpoint's top-level config when upstream unwrapped it.

        Reads ``config.json`` from the source and revision ``get_hf_config``
        used, so top-level fields such as ``enable_audio_output`` are available
        without a second hub round trip. No remote code is loaded.

        Returns:
            The top-level config, or None when the checkpoint was not
            unwrapped or the top-level config cannot be rebuilt.
        """
        hf_config = cls.get_hf_config(model=model, trust_remote_code=trust_remote_code, revision=revision)
        if hf_config is None:
            return None
        try:
            config_source = _materialize_object_storage_configs(model)
            config_dict = get_hf_file_to_dict("config.json", config_source, revision=revision)
            if not config_dict or "thinker_config" not in config_dict:
                return None
            top_model_type = config_dict.get("model_type")
            if not top_model_type or top_model_type == hf_config.model_type:
                return None
            from transformers import CONFIG_MAPPING

            return CONFIG_MAPPING[top_model_type].from_dict(config_dict, name_or_path=str(config_source))
        except Exception as e:
            logger.debug(f"Failed to rebuild the top-level config for {model}: {e}")
            return None

    @classmethod
    def _hf_config_for_resolver(
        cls,
        pipeline_key: str | None,
        hf_config: PretrainedConfig | None,
        *,
        model: str,
        trust_remote_code: bool,
        revision: str | None,
    ) -> PretrainedConfig | None:
        """Give resolver-backed registry keys the pinned top-level config.

        Static ``PipelineConfig`` entries ignore the HF config, so the extra
        ``config.json`` read only happens for keys registered to a resolver.
        """
        if hf_config is None or pipeline_key is None or not callable(OMNI_PIPELINES.get(pipeline_key)):
            return hf_config
        top_config = cls.get_top_level_hf_config(model=model, trust_remote_code=trust_remote_code, revision=revision)
        return hf_config if top_config is None else top_config

    @classmethod
    @functools.cache
    def try_infer_model_type(cls, model: str, trust_remote_code: bool, *, revision: str | None = None) -> str | None:
        """Auto-detect model_type from model directory and apply any model
        specific patches to get the correct model_type str. If we are unable
        to infer it from the model directory, we fall back to the PipelineConfig.

        Args:
            model: Model name or path.
            trust_remote_code: Whether to trust remote code for HF config loading.
            revision: Model revision to use for config discovery.

        Returns:
            model_type as a string; may be None on failure.
        """
        model_type = cls._try_infer_model_type(
            model=model,
            trust_remote_code=trust_remote_code,
            revision=revision,
        )
        if model_type == "vla" and _looks_like_dreamzero(model, revision=revision):
            model_type = "dreamzero"
        return model_type

    @classmethod
    def _try_infer_model_type(cls, model: str, trust_remote_code: bool, *, revision: str | None = None) -> str | None:
        """Auto-detect model_type from model directory.

        Args:
            model: Model name or path.
            trust_remote_code: Whether to trust remote code for HF config loading.
            revision: Model revision to use for config discovery.

        Returns:
            model_type as a string; may be None on failure.
        """
        hf_config = cls.get_hf_config(
            model=model,
            trust_remote_code=trust_remote_code,
            revision=revision,
        )
        model_type = hf_config.model_type if hf_config is not None else None
        if model_type in OMNI_PIPELINES:
            return model_type

        config_source = _materialize_object_storage_configs(model)

        # Fallback: read config.json directly for custom model types that
        # are not registered with transformers (e.g. qwen3_tts).
        if hf_config is None:
            try:
                config_dict = get_hf_file_to_dict("config.json", config_source, revision=revision)
                if config_dict:
                    if "model_type" in config_dict:
                        model_type = config_dict["model_type"]
                    # VoxCPM2-style configs use singular ``architecture`` rather
                    # than HF's standard ``model_type`` / ``architectures``. Accept
                    # it as a fallback so the pipeline registry can still match.
                    elif "architecture" in config_dict and isinstance(config_dict["architecture"], str):
                        model_type = config_dict["architecture"]
                    elif "model" in config_dict and isinstance(config_dict["model"], str):
                        candidate = config_dict["model"].replace("-", "_")
                        if candidate in OMNI_PIPELINES:
                            model_type = candidate
            except Exception as e:
                logger.debug(f"Failed to auto-detect model type for {model}: {e}")
            if model_type in OMNI_PIPELINES:
                return model_type

        # Fallback for diffusers-style models: check model_index.json.
        # Some models (e.g. GLM-Image) have no root config.json but ship a
        # model_index.json with _class_name that maps to a pipeline key via
        # PipelineConfig.diffusers_class_name.
        # Others (e.g. Cosmos3-Nano-Sim-Auto) have an unregistered shared HF
        # model_type but identify their specific pipeline in model_index.json.
        try:
            model_index = get_hf_file_to_dict("model_index.json", config_source, revision=revision)
            if model_index and isinstance(model_index.get("_class_name"), str):
                class_name = model_index["_class_name"]
                matches: list[PipelineConfig] = []
                for obj in OMNI_PIPELINES.values():
                    # If we have a resolver, call it with the optional hf_config
                    # to get the default pipeline config for this key
                    pipeline_cfg = obj(hf_config) if callable(obj) else obj
                    if pipeline_cfg is not None and class_name in (
                        pipeline_cfg.diffusers_class_name,
                        *pipeline_cfg.diffusers_class_aliases,
                    ):
                        matches.append(pipeline_cfg)
                if matches:
                    # Disambiguate a shared Diffusers class by basename; keep the default for ordinary Wan.
                    matched_key = _match_pipeline_key(model, (cfg.model_type for cfg in matches))
                    pipeline_cfg = next((cfg for cfg in matches if cfg.model_type == matched_key), matches[0])
                    logger.info(
                        "Detected pipeline %r from model_index.json (_class_name=%r)",
                        pipeline_cfg.model_type,
                        class_name,
                    )
                    return pipeline_cfg.model_type
        except Exception as e:
            logger.debug(f"Failed to detect model type for diffusers-style models: {e}")

        # Preserve explicit HF metadata when no pipeline class matches. Model
        # directory names must not override an unregistered root model_type.
        if model_type is not None:
            return model_type

        # Final fallback: some models (e.g. CosyVoice3) ship an empty
        # config.json and rely on naming conventions. Match the model path
        # basename against registered pipeline keys — longest match wins
        # so "cosyvoice3" (length 10) beats "cosyvoice" (length 9). Only
        # the basename is scanned so URI segments such as the bucket name
        # cannot select an unrelated pipeline.
        matched = _match_pipeline_key(model, OMNI_PIPELINES.keys())
        if matched == "chatterbox" and _is_removed_chatterbox_turbo_name(model):
            return None
        return matched

    @classmethod
    def get_pipeline_config(
        cls,
        model: str,
        trust_remote_code: bool,
        deploy_config_path: str | None = None,
        user_deploy_config: DeployConfig | None = None,
        *,
        revision: str | None = None,
    ) -> PipelineConfig | None:
        """Resolve the PipelineConfig for a model path/name."""
        model_type = cls.try_infer_model_type(model=model, trust_remote_code=trust_remote_code, revision=revision)
        hf_config = cls.get_hf_config(model=model, trust_remote_code=trust_remote_code, revision=revision)

        # Resolve the deploy config & check if the user set the pipeline;
        # If the pipeline is explicitly set, it takes highest priority
        if user_deploy_config is None:
            user_deploy_config = cls._load_user_deploy_config(deploy_config_path)
        deploy_config_pipe = cls._get_deploy_override_pipe_config(
            cls._hf_config_for_resolver(
                user_deploy_config.pipeline if user_deploy_config is not None else None,
                hf_config,
                model=model,
                trust_remote_code=trust_remote_code,
                revision=revision,
            ),
            user_deploy_config,
        )
        if deploy_config_pipe is not None:
            return deploy_config_pipe

        # Pipeline isn't set in the yaml spec, so we need infer it ourselves.
        if model_type and model_type in OMNI_PIPELINES:
            pipeline_cfg = resolve_pipeline_config(
                model_type,
                cls._hf_config_for_resolver(
                    model_type,
                    hf_config,
                    model=model,
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                ),
            )
            if pipeline_cfg is not None:
                return pipeline_cfg

        if hf_config is not None:
            if model_type is not None:
                logger.warning("Inferred model type %s is not registered to an Omni pipeline", model_type)
            hf_archs = set(getattr(hf_config, "architectures", []) or [])
            if hf_archs:
                for registered in OMNI_PIPELINES.values():
                    pipeline_cfg = registered if isinstance(registered, PipelineConfig) else registered(hf_config)
                    if pipeline_cfg is None:
                        continue
                    predicate = pipeline_cfg.hf_config_predicate
                    if predicate is not None:
                        try:
                            if not predicate(hf_config):
                                logger.debug(
                                    "Pipeline %r matched on architectures %s but its "
                                    "hf_config_predicate rejected the loaded config; "
                                    "continuing fallback search.",
                                    pipeline_cfg.model_type,
                                    sorted(hf_archs.intersection(pipeline_cfg.hf_architectures)),
                                )
                                continue
                        except Exception:
                            logger.exception(
                                "Pipeline %r hf_config_predicate raised; skipping.",
                                pipeline_cfg.model_type,
                            )
                            continue
                    if isinstance(pipeline_cfg, PipelineConfig) and hf_archs.intersection(
                        pipeline_cfg.hf_architectures
                    ):
                        return pipeline_cfg
        return None

    @classmethod
    def _get_deploy_override_pipe_config(
        cls,
        hf_config: PretrainedConfig | None,
        deploy_config: DeployConfig | None,
    ) -> PipelineConfig | None:
        """Resolve an explicit pipeline override from a loaded deploy config."""
        if deploy_config is None or deploy_config.pipeline is None:
            return None

        key = DEPLOY_PIPELINE_ALIASES.get(deploy_config.pipeline, deploy_config.pipeline)
        pipeline_cfg = resolve_pipeline_config(key, hf_config)
        if pipeline_cfg is None:
            raise KeyError(
                f"Pipeline {deploy_config.pipeline!r} from deploy config is not registered "
                f"to OMNI_PIPELINES. Available: {sorted(OMNI_PIPELINES)}"
            )
        return pipeline_cfg

    @staticmethod
    def _load_user_deploy_config(deploy_config_path: str | None) -> DeployConfig | None:
        """Load an explicit deploy YAML once for resolution and construction."""
        if deploy_config_path is None:
            return None
        deploy_path = Path(deploy_config_path)
        if not deploy_path.exists() and deploy_path.parent == Path("."):
            candidate = _DEPLOY_DIR / deploy_path
            if candidate.exists():
                deploy_path = candidate
        if not deploy_path.exists():
            raise FileNotFoundError(f"Deploy config not found: {deploy_path}")
        return load_deploy_config(deploy_path)

    @staticmethod
    def _resolve_lance_checkpoint_output(pipeline_cfg: PipelineConfig, model: str) -> PipelineConfig:
        """Label the Lance video checkpoint as video without changing image Lance."""
        if pipeline_cfg.model_type != "lance" or _name_match_candidate(model) != "Lance_3B_Video":
            return pipeline_cfg
        return replace(
            pipeline_cfg,
            stages=tuple(
                replace(stage, final_output_type="video") if stage.final_output else stage
                for stage in pipeline_cfg.stages
            ),
        )

    @classmethod
    def create_from_model(
        cls,
        model: str,
        *,
        trust_remote_code: bool | None,
        cli_overrides: dict[str, Any],
        deploy_config_path: str | None,
        strategy_specs: Mapping[Any, Any] | None = None,
    ) -> VllmOmniConfig | None:
        """Build the structured Omni config for a model/deploy pair."""
        implicit_deploy = deploy_config_path is None
        user_deploy_config = cls._load_user_deploy_config(deploy_config_path)
        pipeline_cfg = cls.get_pipeline_config(
            model=model,
            # HF config resolution needs a real bool: transformers treats
            # None as "prompt for consent", which blocks non-interactively.
            trust_remote_code=bool(trust_remote_code),
            deploy_config_path=deploy_config_path,
            user_deploy_config=user_deploy_config,
            revision=cli_overrides.get("revision"),
        )
        if pipeline_cfg is None:
            return None
        pipeline_cfg = cls._resolve_lance_checkpoint_output(pipeline_cfg, model)

        # Keep the typed representation's topology in lockstep with the
        # compatibility launch representation. The aligner is a real extra
        # stage, not an engine-only setting, so it must be injected before
        # either representation is built.
        if user_deploy_config is None:
            if pipeline_cfg.default_deploy_config_name is not None:
                default_deploy_path = _DEPLOY_DIR / pipeline_cfg.default_deploy_config_name
                user_deploy_config = load_deploy_config(default_deploy_path)
                deploy_config_path = str(default_deploy_path)
            else:
                user_deploy_config = DeployConfig()
        from vllm_omni.utils.forced_aligner import inject_forced_aligner_stage

        pipeline_cfg, user_deploy_config = inject_forced_aligner_stage(pipeline_cfg, user_deploy_config, cli_overrides)
        registry_cli_overrides = with_trust_remote_code_override(
            {**cli_overrides, "model": model},
            trust_remote_code,
        )
        config = VllmOmniConfig.from_pipeline_config(
            pipeline_cfg,
            user_deploy_config=user_deploy_config,
            deploy_config_path=deploy_config_path,
            cli_overrides=registry_cli_overrides,
            strategy_specs=strategy_specs,
        )
        if implicit_deploy and not strategy_specs and pipeline_cfg.model_type == "qwen3_tts":
            configure_talker_prefill_grid(pipeline_cfg, config)
        return config

    @classmethod
    def create_legacy_stage_configs_from_model(
        cls,
        model: str,
        *,
        trust_remote_code: bool | None,
        cli_overrides: dict[str, Any],
        deploy_config_path: str | None,
        strategy_specs: Mapping[Any, Any] | None = None,
    ) -> tuple[list[StageConfig] | None, str | None]:
        """Build the migration-only runtime ABI from the shared resolution.

        The engine still consumes the legacy ``StageConfig``/OmegaConf shape.
        This method is the resolver's temporary compatibility bridge, not an
        alternative production source-selection entrypoint and not a stable
        public contract. RFC #4021 will remove it as runtime consumers move to
        ``VllmOmniConfig``.
        """
        user_deploy_config = cls._load_user_deploy_config(deploy_config_path)
        pipeline_cfg = cls.get_pipeline_config(
            model=model,
            # See create_from_model: HF resolution needs a real bool.
            trust_remote_code=bool(trust_remote_code),
            deploy_config_path=deploy_config_path,
            user_deploy_config=user_deploy_config,
            revision=cli_overrides.get("revision"),
        )
        if pipeline_cfg is None:
            return None, None
        pipeline_cfg = cls._resolve_lance_checkpoint_output(pipeline_cfg, model)

        legacy_cli_overrides = with_trust_remote_code_override(cli_overrides, trust_remote_code)
        return cls._create_legacy_from_registry(
            pipeline_cfg,
            legacy_cli_overrides,
            deploy_config_path,
            user_deploy_config=user_deploy_config,
            strategy_specs=strategy_specs,
        )

    @classmethod
    def _create_legacy_from_registry(
        cls,
        pipeline_cfg: PipelineConfig,
        cli_overrides: dict[str, Any],
        deploy_config_path: str | None = None,
        user_deploy_config: DeployConfig | None = None,
        strategy_specs: Mapping[Any, Any] | None = None,
    ) -> tuple[list[StageConfig], str | None]:
        """Return the existing two-value legacy runtime ABI."""
        resolved = cls._resolve_legacy_from_registry(
            pipeline_cfg,
            cli_overrides,
            deploy_config_path,
            user_deploy_config,
            strategy_specs,
        )
        return resolved.stage_configs, resolved.omni_lb_policy

    @classmethod
    def _resolve_legacy_from_registry(
        cls,
        pipeline_cfg: PipelineConfig,
        cli_overrides: dict[str, Any],
        deploy_config_path: str | None = None,
        user_deploy_config: DeployConfig | None = None,
        strategy_specs: Mapping[Any, Any] | None = None,
    ) -> _LegacyConfigResolution:
        """Create runtime stages and retain their effective topology.

        Precedence: caller-typed (non-None) value > deploy YAML >
        StageDeployConfig dataclass default.
        """
        cli_overrides = normalize_pipeline_cli_overrides(pipeline_cfg, cli_overrides)
        deploy_cfg: DeployConfig | None
        if user_deploy_config is not None:
            deploy_cfg = user_deploy_config
        elif deploy_config_path is not None:
            deploy_cfg = cls._load_user_deploy_config(deploy_config_path)
            assert deploy_cfg is not None
        elif pipeline_cfg.default_deploy_config_name is not None:
            deploy_cfg = load_deploy_config(_DEPLOY_DIR / pipeline_cfg.default_deploy_config_name)
            assert deploy_cfg is not None
        else:
            deploy_cfg = DeployConfig()

        assert deploy_cfg is not None

        cli_async_chunk = cli_overrides.get("async_chunk")
        if cli_async_chunk is not None:
            deploy_cfg.async_chunk = bool(cli_async_chunk)

        from vllm_omni.utils.forced_aligner import inject_forced_aligner_stage

        pipeline_cfg, deploy_cfg = inject_forced_aligner_stage(pipeline_cfg, deploy_cfg, cli_overrides)

        stages = merge_pipeline_deploy(
            pipeline_cfg, deploy_cfg, cli_overrides=cli_overrides, allow_auto_lingbot_profile=not strategy_specs
        )

        # Overlay declarative parallel strategies (opt-in) before CLI overrides.
        applied = cls._apply_strategy_specs(stages, strategy_specs)

        explicit_overrides = {k: v for k, v in cli_overrides.items() if v is not None}

        for stage in stages:
            stage.runtime_overrides = cls._merge_cli_overrides(stage, explicit_overrides)

        # Re-validate the resolved layout now that CLI overrides are on top.
        cls._reconcile_strategy_with_cli(stages, applied)

        omni_lb_policy = applied.omni_lb_policy if applied is not None else None
        return _LegacyConfigResolution(
            stage_configs=stages,
            pipeline_config=pipeline_cfg,
            omni_lb_policy=omni_lb_policy,
        )

    @staticmethod
    def _apply_strategy_specs(
        stages: list[StageConfig],
        strategy_specs: Mapping[Any, Any] | None,
    ) -> Any:
        """Overlay derived parallel sizing onto merged stages (opt-in).

        ``omni_lb_policy`` cannot be set from stage configs (omni reads it once
        at orchestrator construction), so a derived non-default policy is logged
        here and carried on the returned ``StrategyApplyResult`` for the caller
        to hand to the orchestrator.

        Returns the ``StrategyApplyResult`` (or ``None`` when no strategy was
        supplied) so the caller can re-validate the resolved layout once CLI
        overrides have been merged on top, and read its ``omni_lb_policy``.
        """
        if not strategy_specs:
            return None
        from vllm_omni.config.composable_parallel import apply_strategy_specs

        # Device counts are checked in _reconcile_strategy_with_cli, after CLI
        # overrides (e.g. --stage-overrides devices) are merged.
        applied = apply_strategy_specs(stages, strategy_specs, check_devices=False)
        if applied.omni_lb_policy is not None:
            logger.info(
                "[composable_parallel] strategy derived omni_lb_policy=%r; it will be applied "
                "to the orchestrator unless an explicit --omni-lb-policy was given.",
                applied.omni_lb_policy,
            )
        return applied

    @staticmethod
    def _reconcile_strategy_with_cli(
        stages: list[StageConfig],
        applied: Any,
    ) -> None:
        """Reconcile CLI overrides applied *after* a strategy overlay.

        CLI overrides are applied last (in ``to_omegaconf``), so for any stage a
        strategy touched we must (a) warn loudly when a CLI arg overrides a
        strategy-declared axis — the strategy is meant to be the single writer
        for the axes it declares, so a silent CLI win is surprising — and
        (b) re-run the device-count check against the *effective* (post-CLI)
        ``tp``/``dp``/``pp``/``num_replicas``/``devices`` so a CLI
        ``--devices``/``--tensor-parallel-size``/``--num-replicas`` cannot slip
        past the pre-spawn guard that exists to prevent silent OOMs.
        """
        if applied is None:
            return
        from vllm_omni.config.composable_parallel import check_device_layout

        # Axis kind -> (engine-arg field, strategy-derived attribute on the cfg).
        axis_fields = {
            "tp": ("tensor_parallel_size", "tensor_parallel_size"),
            "dp": ("data_parallel_size", "data_parallel_size"),
            "pp": ("pipeline_parallel_size", "pipeline_parallel_size"),
        }

        for stage in stages:
            cfg = applied.per_stage_config.get(stage.stage_id)
            if cfg is None:
                continue
            overrides = stage.runtime_overrides or {}
            declared = set(cfg.l1_owners.keys())

            for kind, (field_name, attr) in axis_fields.items():
                if kind in declared and overrides.get(field_name) is not None:
                    cli_val = overrides[field_name]
                    derived = getattr(cfg, attr)
                    if cli_val != derived:
                        logger.warning(
                            "[composable_parallel] stage %s: CLI %s=%s overrides the "
                            "strategy-derived %s=%s. The CLI value wins; remove one to avoid ambiguity.",
                            stage.stage_id,
                            field_name,
                            cli_val,
                            field_name,
                            derived,
                        )
            if "stage_replica" in declared and overrides.get("num_replicas") is not None:
                cli_val = overrides["num_replicas"]
                if cli_val != cfg.stage_replica_size:
                    logger.warning(
                        "[composable_parallel] stage %s: CLI num_replicas=%s overrides the "
                        "strategy-derived num_replicas=%s. The CLI value wins; remove one to avoid ambiguity.",
                        stage.stage_id,
                        cli_val,
                        cfg.stage_replica_size,
                    )

            def _eff(field_name: str, fallback: Any) -> Any:
                val = overrides.get(field_name)
                return val if val is not None else fallback

            def _eff_degree(field_name: str, source: dict[str, Any]) -> int:
                # Single place the per-axis "default to 1" fallback is applied,
                # for both the override and the YAML-default sides (see the
                # _DEFAULT_PARALLEL_DEGREE TODO).
                value = _eff(field_name, source.get(field_name, _DEFAULT_PARALLEL_DEGREE))
                return int(value or _DEFAULT_PARALLEL_DEGREE)

            check_device_layout(
                _eff("devices", stage.yaml_runtime.get("devices")),
                tensor_parallel_size=_eff_degree("tensor_parallel_size", stage.yaml_engine_args),
                data_parallel_size=_eff_degree("data_parallel_size", stage.yaml_engine_args),
                pipeline_parallel_size=_eff_degree("pipeline_parallel_size", stage.yaml_engine_args),
                num_replicas=_eff_degree("num_replicas", stage.yaml_runtime),
                role=stage.model_stage,
            )

    @classmethod
    def _normalize_default_diffusion(
        cls,
        kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], DiffusionParallelConfig, dict[str, Any], str]:
        """Normalize inputs shared by typed and compatibility diffusion builders."""
        kwargs = normalize_and_validate_diffusion_engine_ingress_kwargs(kwargs, stage_id=0)
        raw_sampling_params = kwargs.get("default_sampling_params")
        if isinstance(raw_sampling_params, str):
            raw_sampling_params = json.loads(raw_sampling_params)
        if not isinstance(raw_sampling_params, Mapping):
            raw_sampling_params = None
        default_sampling_params = dict(raw_sampling_params.get("0", {})) if raw_sampling_params else {}

        parallel_config = DiffusionParallelConfig.from_stage_overrides(kwargs)
        if kwargs.get("num_gpus") is not None:
            parallel_config.resolve_data_parallel_size(int(kwargs["num_gpus"]))
        # Ingress keeps the engine spelling; canonicalize it before filtering
        # to terminal diffusion fields. Conflicts were validated at ingress.
        quantization = kwargs.pop("quantization", None)
        if quantization is not None:
            kwargs["quantization_config"] = quantization
        diffusion_config_fields = frozenset(config_field.name for config_field in fields(OmniDiffusionConfig))
        engine_args = OmniDiffusionConfig.normalize_init_kwargs(
            {name: value for name, value in kwargs.items() if name in diffusion_config_fields}
        )

        model_class_name = engine_args.get("model_class_name")
        final_output_type = get_diffusion_output_type(model_class_name)
        logger.info(
            "Resolved generic diffusion final_output_type=%r for model_class_name=%r.",
            final_output_type,
            model_class_name,
        )
        return engine_args, parallel_config, default_sampling_params, final_output_type

    @classmethod
    def create_default_diffusion(cls, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
        """Build the temporary runtime ABI for a generic diffusion stage.

        The terminal diffusion config owns engine defaults and normalization;
        this compatibility builder only adds Omni stage topology, request
        defaults, and device placement.
        """
        engine_args, parallel_config, default_sampling_params, final_output_type = cls._normalize_default_diffusion(
            kwargs
        )
        engine_args["parallel_config"] = asdict(parallel_config)
        engine_args["model_stage"] = "diffusion"

        return [
            {
                "stage_id": 0,
                "stage_type": StageType.DIFFUSION.value,
                "runtime": {
                    "process": True,
                    "devices": ",".join(str(i) for i in range(parallel_config.world_size)),
                },
                "engine_args": engine_args,
                "default_sampling_params": default_sampling_params,
                "final_output": True,
                "final_output_type": final_output_type,
            }
        ]

    @classmethod
    def create_typed_default_diffusion(
        cls,
        model: str,
        kwargs: dict[str, Any],
        *,
        deploy_config_path: str | None = None,
        default_model_class_name: str | None = None,
    ) -> VllmOmniConfig:
        """Build generic diffusion directly into the structured runtime config."""
        if deploy_config_path is not None:
            return cls._create_typed_diffusion_from_deploy(model, kwargs, deploy_config_path, default_model_class_name)
        if default_model_class_name is not None:
            kwargs = {"model_class_name": default_model_class_name, **kwargs}
        engine_overrides, parallel_config, default_sampling_params, final_output_type = (
            cls._normalize_default_diffusion(kwargs)
        )
        engine_overrides.update(asdict(parallel_config))
        model_class_name = engine_overrides.get("model_class_name")
        pipeline = PipelineConfig(
            model_type="generic_diffusion",
            model_arch=str(model_class_name or ""),
            stages=(
                StagePipelineConfig(
                    stage_id=0,
                    model_stage="diffusion",
                    execution_type=StageExecutionType.DIFFUSION,
                    final_output=True,
                    final_output_type=final_output_type,
                ),
            ),
        )

        # These values have already been normalized for this diffusion stage.
        # Scope them explicitly so diffusion-only fields such as engine_backend
        # and extras are not filtered by the global LLM CLI argument surface.
        stage_overrides = {
            f"stage_0_{key}": value for key, value in engine_overrides.items() if key not in {"model", "stage_id"}
        }
        stage_overrides["stage_0_devices"] = (
            kwargs.get("stage_0_devices")
            or kwargs.get("devices")
            or ",".join(str(i) for i in range(parallel_config.world_size))
        )
        for name in ("num_replicas", "env"):
            if kwargs.get(name) is not None:
                stage_overrides[f"stage_0_{name}"] = kwargs[name]
        # Caller defaults belong to deployment, not immutable pipeline constraints:
        # explicit request sampling parameters must still be able to override them.
        return VllmOmniConfig.from_pipeline_config(
            pipeline,
            cli_overrides={
                "model": model,
                **stage_overrides,
                "default_sampling_params": {"0": default_sampling_params},
            },
        )

    @classmethod
    def _create_typed_diffusion_from_deploy(
        cls,
        model: str,
        kwargs: dict[str, Any],
        deploy_config_path: str,
        default_model_class_name: str | None,
    ) -> VllmOmniConfig:
        """Merge deployment sources before deriving generic diffusion defaults."""
        deploy = cls._load_user_deploy_config(deploy_config_path)
        assert deploy is not None
        if not any(stage.stage_id == 0 for stage in deploy.stages):
            deploy.stages.append(StageDeployConfig(stage_id=0))

        # Ingress normalization preserves omission. The compatibility builder's
        # terminal defaults (dtype, cache, and parallel degrees) are not CLI
        # overrides and must not replace deploy or platform values.
        explicit = normalize_and_validate_diffusion_engine_ingress_kwargs(kwargs, stage_id=0)
        if isinstance(explicit.get("parallel_config"), DiffusionParallelConfig):
            explicit["parallel_config"] = asdict(explicit["parallel_config"])
        quantization = explicit.pop("quantization", None)
        if quantization is not None:
            explicit["quantization_config"] = quantization

        sampling = explicit.pop("default_sampling_params", None)
        devices = explicit.pop("stage_0_devices", None)
        if devices is not None:
            explicit["devices"] = devices
        stage_overrides = {
            f"stage_0_{key}": value
            for key, value in explicit.items()
            if key not in {"model", "stage_id"} and value is not None
        }
        # Engine aliases have already been normalized into stage overrides.
        # Only keep global inputs consumed outside that stage projection.
        global_overrides = _orchestrator_cli_overrides(kwargs)
        if kwargs.get("async_chunk") is not None:
            global_overrides["async_chunk"] = kwargs["async_chunk"]
        model_class_name = explicit.get("model_class_name") or default_model_class_name
        pipeline = PipelineConfig(
            model_type="generic_diffusion",
            model_arch=str(model_class_name or ""),
            stages=(
                StagePipelineConfig(
                    stage_id=0,
                    model_stage="diffusion",
                    model_arch=model_class_name,
                    execution_type=StageExecutionType.DIFFUSION,
                    final_output=True,
                    final_output_type=get_diffusion_output_type(model_class_name),
                ),
            ),
        )
        config = VllmOmniConfig.from_pipeline_config(
            pipeline,
            user_deploy_config=deploy,
            deploy_config_path=deploy_config_path,
            cli_overrides={"model": model, **global_overrides, **stage_overrides, "default_sampling_params": sampling},
        )
        stage = config.stage_configs[0]
        assert isinstance(stage, VllmOmniDiffusionStageConfig)
        parallel_inputs = {
            item.name: getattr(stage.parallel_config, item.name)
            for item in fields(DiffusionParallelConfig)
            if item.init
        }
        parallel_inputs["sequence_parallel_size"] = cls._generic_sequence_parallel_size(deploy, explicit)
        if "data_parallel_size" not in getattr(stage.parallel_config, "_omni_explicit_fields", ()):
            parallel_inputs["data_parallel_size"] = None
        parallel = DiffusionParallelConfig(**parallel_inputs)
        if explicit.get("num_gpus") is not None:
            data_parallel_size = parallel.resolve_data_parallel_size(int(explicit["num_gpus"]))
            stage.parallel_config = replace(stage.parallel_config, data_parallel_size=data_parallel_size)
            stage.runtime_config.num_gpus = parallel.world_size
        if stage.runtime_config.devices is None:
            stage.runtime_config.devices = ",".join(str(i) for i in range(stage.parallel_config.world_size))
        resolved_model_class = stage.diffusion_config.model_class_name
        output_type = get_diffusion_output_type(resolved_model_class)
        if resolved_model_class != model_class_name or output_type != stage.final_output_type:
            topology = replace(
                stage.stage_pipeline_config, model_arch=resolved_model_class, final_output_type=output_type
            )
            stage.stage_pipeline_config = topology
            stage.model_config.model_arch = resolved_model_class
            stage.diffusion_config.model_arch = resolved_model_class
            config.pipeline_config = replace(pipeline, model_arch=str(resolved_model_class or ""), stages=(topology,))
        return config

    @staticmethod
    def _generic_sequence_parallel_size(deploy: DeployConfig, explicit: Mapping[str, Any]) -> int | None:
        """Recover the caller's SP check before the typed stage derives its own size."""
        from vllm_omni.platforms import current_omni_platform

        stage = next(stage for stage in deploy.stages if stage.stage_id == 0)
        sources = [{"sequence_parallel_size": stage.sequence_parallel_size, **stage.engine_extras}]
        device = current_omni_platform.device_name
        platform = (deploy.platforms or {}).get(device.lower(), {}) if device else {}
        for entry in platform.get("stages", []):
            if entry["stage_id"] == 0:
                options = _extract_platform_overrides(entry).overrides
                sources.append({**options, **(options.get("engine_extras") or {})})
        sources.append(dict(explicit))

        # A higher-priority degree changes the product. Only an SP size
        # declared alongside it (or above it) is a constraint on that product.
        for source in reversed(sources):
            options = {**source, **(source.get("parallel_config") or {})}
            if options.get("sequence_parallel_size") is not None:
                return options["sequence_parallel_size"]
            if any(options.get(key) is not None for key in ("ulysses_degree", "ring_degree", "allgather_degree")):
                break
        return None

    @classmethod
    def _merge_cli_overrides(
        cls,
        stage: StageConfig,
        cli_overrides: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge global and per-stage (``stage_N_*``) CLI overrides.

        Orchestrator-owned keys are filtered by ``build_stage_runtime_overrides``
        using ``OrchestratorArgs`` as the single source of truth; unknown
        server/uvicorn keys are dropped downstream by
        ``filter_dataclass_kwargs(OmniEngineArgs, ...)``.
        """
        return build_stage_runtime_overrides(stage.stage_id, cli_overrides)
